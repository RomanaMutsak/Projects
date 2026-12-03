"""Flask REST API + веб-дашборд для оцінки вартості нерухомості.

Запуск (розробка):   python app.py              -> http://localhost:5000
Запуск (prod):       gunicorn --bind 0.0.0.0:5000 "app:create_app()"

Ендпоінти
---------
GET  /                      веб-дашборд (калькулятор, аналіз даних, якість моделі)
GET  /health                перевірка стану сервісу
GET  /model/info            інформація про модель та її метрики
GET  /api/dashboard         дані для графіків (EDA, порівняння моделей, важливість ознак)
GET  /metrics               метрики активної моделі
POST /predict/price         прогноз ціни + 80% інтервал
POST /predict/sensitivity   аналіз «що, якщо»: як зміниться ціна при зміні характеристик

Навчання з інтерфейсу (див. training.py):
GET  /train/options         алгоритми, гіперпараметри, датасети
POST /data/upload           завантажити CSV (multipart, поле file) -> перевірка + попередній перегляд
GET  /data/preview          попередній перегляд датасету (?dataset_id=builtin)
POST /train                 навчити модель: {"dataset_id", "algorithm", "params", "early_stopping"}
GET  /models                журнал експериментів і активна версія
GET  /models/<run_id>       деталі запуску
POST /models/activate       {"run_id": "..."} або {"run_id": "default"} — змінити модель сервісу

Документація API: GET /docs (Swagger UI), GET /openapi.json
"""
import json
import logging
import os

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from features import (
    BINARY_COLS, FURNISHING_VALUES, INPUT_COLUMNS, NUMERIC_COLS,
    engineer_features, to_binary,
)
from training import ALGORITHMS, METRIC_INFO, Trainer, parse_params

DEFAULT_MODEL_PATH = os.getenv("MODEL_PATH", "models/house_price_model.pkl")
DEFAULT_DASHBOARD_PATH = os.getenv("DASHBOARD_PATH", "models/dashboard_data.json")

# (мінімум, максимум, чи має бути цілим)
LIMITS = {
    "area": (100, 100_000, False),
    "bedrooms": (0, 15, True),
    "bathrooms": (0, 15, True),
    "stories": (1, 10, True),
    "parking": (0, 10, True),
}

# Діапазони для аналізу чутливості — у межах навчальних даних,
# бо дерев'яні моделі не екстраполюють за межі побаченого.
SENSITIVITY_AREA = (1650, 16200, 40)
SENSITIVITY_DISCRETE = {
    "bedrooms": [1, 2, 3, 4, 5, 6],
    "bathrooms": [1, 2, 3, 4],
    "stories": [1, 2, 3, 4],
    "parking": [0, 1, 2, 3],
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("house-price-api")


def validate_payload(data):
    """Повертає список помилок. Порожній список = запит валідний."""
    errors = []
    missing = [c for c in INPUT_COLUMNS if c not in data]
    if missing:
        errors.append(f"Відсутні поля: {missing}")

    for col in NUMERIC_COLS:
        if col not in data:
            continue
        value = data[col]
        lo, hi, must_be_int = LIMITS[col]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{col}: очікується число, отримано {value!r}")
            continue
        if must_be_int and float(value) != int(value):
            errors.append(f"{col}: очікується ціле число, отримано {value!r}")
        if not lo <= value <= hi:
            errors.append(f"{col}: має бути в межах [{lo}, {hi}], отримано {value!r}")

    for col in BINARY_COLS:
        if col in data:
            try:
                to_binary(data[col])
            except ValueError:
                errors.append(f"{col}: очікується yes/no, отримано {data[col]!r}")

    if "furnishingstatus" in data:
        if str(data["furnishingstatus"]).strip().lower() not in FURNISHING_VALUES:
            errors.append(
                f"furnishingstatus: дозволено {FURNISHING_VALUES}, "
                f"отримано {data['furnishingstatus']!r}"
            )
    return errors


def _normalize(data):
    """Приводить валідний запит до канонічного вигляду (yes/no, нижній регістр)."""
    out = {c: data[c] for c in INPUT_COLUMNS}
    for col in BINARY_COLS:
        out[col] = "yes" if to_binary(data[col]) else "no"
    out["furnishingstatus"] = str(data["furnishingstatus"]).strip().lower()
    return out


def create_app(model_path=None, dashboard_path=None, registry_dir=None, uploads_dir=None):
    app = Flask(__name__)
    app.json.ensure_ascii = False  # читабельні українські повідомлення

    path = model_path or DEFAULT_MODEL_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Файл моделі не знайдено: {path}. Спочатку запустіть ноутбук "
            "house_price_prediction.ipynb, щоб навчити та зберегти модель."
        )
    app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024   # завантаження CSV до 5 МБ
    base_dir = os.path.dirname(os.path.abspath(__file__))
    trainer = Trainer(base_dir, registry_dir or os.getenv("REGISTRY_DIR"), uploads_dir or os.getenv("UPLOADS_DIR"))
    default_artifact = joblib.load(path)
    cur = {}   # активна модель; змінюється через /models/activate

    def use(artifact, run_id):
        cur.update(artifact=artifact, model=artifact["model"], interval=artifact["interval"], run_id=run_id)
        log.info("Активна модель: %s", artifact["model_name"])

    def sync_active():
        """Кілька gunicorn-воркерів: активна версія зберігається у файлі, кожен воркер звіряється з ним."""
        mtime = trainer.active_mtime()
        if cur.get("mtime") == mtime:
            return
        run_id = trainer.active_id()
        try:
            artifact = default_artifact if run_id == "default" else trainer.artifact(run_id)
        except (FileNotFoundError, ValueError):
            log.warning("Активну версію %s не знайдено, використовується модель з ноутбука", run_id)
            artifact, run_id = default_artifact, "default"
        use(artifact, run_id)
        cur["mtime"] = mtime

    sync_active()
    app.before_request(sync_active)

    dash_path = dashboard_path or os.path.join(os.path.dirname(path), "dashboard_data.json")
    if not os.path.exists(dash_path):
        dash_path = DEFAULT_DASHBOARD_PATH
    dashboard = None
    if os.path.exists(dash_path):
        with open(dash_path, encoding="utf-8") as f:
            dashboard = json.load(f)
    else:
        log.warning("Дані для дашборду не знайдено (%s): графіки аналітики будуть недоступні", dash_path)

    def predict_many(rows):
        return cur["model"].predict(engineer_features(pd.DataFrame(rows)))

    def bad_request(data):
        if not isinstance(data, dict):
            return jsonify({"error": "Тіло запиту має бути JSON-об'єктом"}), 400
        errors = validate_payload(data)
        if errors:
            return jsonify({"error": "Невалідний запит", "details": errors}), 400
        return None

    # ---------- сторінки ----------
    @app.get("/")
    def index():
        return render_template("index.html", model_name=cur["artifact"]["model_name"])

    # ---------- службові ----------
    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model": cur["artifact"]["model_name"], "version": cur["run_id"]})

    @app.get("/model/info")
    def model_info():
        a = cur["artifact"]
        return jsonify({
            "model": a["model_name"],
            "version": cur["run_id"],
            "trained_at": a["trained_at"],
            "metrics_test": a["metrics_test"],
            "input_fields": INPUT_COLUMNS,
            "interval_level": cur["interval"]["level"],
        })

    @app.get("/metrics")
    def metrics():
        a = cur["artifact"]
        return jsonify({"model": a["model_name"], "version": cur["run_id"], "metrics_test": a["metrics_test"],
                        "interval": cur["interval"]})

    @app.get("/api/dashboard")
    def dashboard_data():
        if dashboard is None:
            return jsonify({"error": "Дані для дашборду відсутні. Запустіть ноутбук, "
                                     "щоб створити models/dashboard_data.json"}), 404
        return jsonify(dashboard)

    # ---------- прогноз ----------
    @app.post("/predict/price")
    def predict_price():
        data = request.get_json(silent=True)
        err = bad_request(data)
        if err:
            return err
        try:
            price = float(predict_many([_normalize(data)])[0])
        except Exception:  # непередбачена помилка — логуємо, клієнту не розкриваємо деталей
            log.exception("Помилка під час прогнозу")
            return jsonify({"error": "Внутрішня помилка сервера"}), 500

        log.info("Прогноз: %.0f", price)
        interval = cur["interval"]
        return jsonify({
            "predicted_price": round(price),
            "price_range": {
                "min": round(price * interval["low_ratio"]),
                "max": round(price * interval["high_ratio"]),
                "level": interval["level"],
            },
            "model": cur["artifact"]["model_name"],
        })

    @app.post("/predict/sensitivity")
    def predict_sensitivity():
        """Аналіз «що, якщо»: усі варіанти рахуються одним пакетним викликом моделі."""
        data = request.get_json(silent=True)
        err = bad_request(data)
        if err:
            return err
        base = _normalize(data)

        rows, tags = [base], [("base", None, None)]

        lo, hi, n = SENSITIVITY_AREA
        for a in np.linspace(lo, hi, n):
            rows.append(dict(base, area=int(round(a))))
            tags.append(("area", None, int(round(a))))

        for col, values in SENSITIVITY_DISCRETE.items():
            for v in values:
                rows.append(dict(base, **{col: v}))
                tags.append(("discrete", col, v))

        for col in BINARY_COLS:
            flipped = "no" if base[col] == "yes" else "yes"
            rows.append(dict(base, **{col: flipped}))
            tags.append(("toggle", col, flipped))

        for v in FURNISHING_VALUES:
            rows.append(dict(base, furnishingstatus=v))
            tags.append(("furnishing", None, v))

        try:
            preds = predict_many(rows)
        except Exception:
            log.exception("Помилка під час аналізу чутливості")
            return jsonify({"error": "Внутрішня помилка сервера"}), 500

        base_price = float(preds[0])
        interval = cur["interval"]
        area_curve, discrete, toggles, furnishing = [], {c: [] for c in SENSITIVITY_DISCRETE}, [], []
        for (kind, col, val), p in zip(tags[1:], preds[1:]):
            p = float(p)
            if kind == "area":
                area_curve.append({"x": val, "y": round(p)})
            elif kind == "discrete":
                discrete[col].append({"x": val, "y": round(p)})
            elif kind == "toggle":
                # ефект опції = ціна «з опцією» мінус ціна «без опції»
                with_opt, without_opt = (p, base_price) if val == "yes" else (base_price, p)
                toggles.append({"feature": col, "current": base[col],
                                "effect": round(with_opt - without_opt)})
            elif kind == "furnishing":
                furnishing.append({"x": val, "y": round(p)})

        return jsonify({
            "base_price": round(base_price),
            "interval": {"low_ratio": interval["low_ratio"], "high_ratio": interval["high_ratio"],
                         "level": interval["level"]},
            "area_curve": area_curve,
            "discrete": discrete,
            "toggles": toggles,
            "furnishing": furnishing,
        })

    # ---------- навчання з інтерфейсу ----------
    register_training(app, trainer, cur, default_artifact)
    register_docs(app)
    return app


def register_training(app, trainer, cur, default_artifact):
    @app.errorhandler(413)
    def too_large(_):
        return jsonify({"error": "Файл завеликий (максимум 5 МБ)"}), 413

    @app.get("/train/options")
    def train_options():
        return jsonify({
            "task": "regression",
            "algorithms": [{"key": k, **v} for k, v in ALGORITHMS.items()],
            "datasets": trainer.datasets(),
            "metrics": METRIC_INFO,
            "primary_metric": "MAPE, %",
            "default_algorithm": "ensemble",
            "currency": "₹",
            "cv_label": "CV (5 фолдів)",
            "upload": {"mode": "dataset", "required_columns": INPUT_COLUMNS + ["price"], "max_mb": 5},
            "validation": "train/test 80/20 (random_state=42) + 5-fold KFold на train",
        })

    @app.post("/data/upload")
    def data_upload():
        f = request.files.get("file")
        if f is None or not f.filename:
            return jsonify({"error": "Очікується файл CSV у полі file (multipart/form-data)"}), 400
        if not f.filename.lower().endswith(".csv"):
            return jsonify({"error": "Підтримується лише формат CSV"}), 400
        prev, errors = trainer.upload(f.filename, f.read())
        if errors:
            return jsonify({"error": "Файл не пройшов перевірку", "details": errors}), 400
        log.info("Завантажено датасет %s: %d рядків", prev["dataset_id"], prev["n_rows"])
        return jsonify(prev)

    @app.get("/data/preview")
    def data_preview():
        from training import preview
        dataset_id = request.args.get("dataset_id", "builtin")
        try:
            df, name, warnings, _ = trainer.load_dataset(dataset_id)
        except (FileNotFoundError, ValueError) as e:
            return jsonify({"error": str(e)}), 404
        return jsonify(preview(df, name, dataset_id, warnings))

    @app.post("/train")
    def train():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Тіло запиту має бути JSON-об'єктом"}), 400
        algo = data.get("algorithm")
        params, errors = parse_params(algo, data.get("params"))
        es = data.get("early_stopping", False)
        if not isinstance(es, bool):
            errors.append("early_stopping: очікується true/false")
        if errors:
            return jsonify({"error": "Невалідний запит", "details": errors}), 400
        try:
            result = trainer.train(data.get("dataset_id", "builtin"), algo, params, es)
        except (FileNotFoundError, ValueError) as e:
            return jsonify({"error": "Не вдалося навчити модель", "details": [str(e)]}), 400
        except Exception:
            log.exception("Помилка навчання")
            return jsonify({"error": "Внутрішня помилка під час навчання"}), 500
        log.info("Навчено %s за %.1f с: тест MAPE %.2f%%", result["run_id"], result["duration_s"],
                 result["metrics"]["test"]["MAPE, %"])
        return jsonify(result)

    nb_cv = {}
    try:   # CV-метрики моделі з ноутбука (для порівняння в журналі експериментів)
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "dashboard_data.json"), encoding="utf-8") as f:
            row = next(r for r in json.load(f)["models"]["cv"] if r["name"] == default_artifact["model_name"])
        nb_cv = {"RMSE": row["CV RMSE"], "MAE": row["CV MAE"], "R2": row["CV R2"]}
    except (OSError, StopIteration, KeyError):
        pass

    @app.get("/models")
    def models():
        a = default_artifact
        return jsonify({
            "active": cur["run_id"],
            "default": {"run_id": "default", "name": a["model_name"] + " (ноутбук)", "metrics_test": a["metrics_test"],
                        "dataset": "Housing.csv (вбудований)",
                        "metrics_cv": nb_cv,
                        "trained_at": a["trained_at"]},
            "runs": trainer.runs(),
        })

    @app.get("/models/<run_id>")
    def model_detail(run_id):
        rec = trainer.run(run_id)
        if rec is None:
            return jsonify({"error": f"Запуск {run_id} не знайдено"}), 404
        try:
            charts = trainer.artifact(run_id).get("charts", [])
        except (FileNotFoundError, ValueError):
            charts = []
        return jsonify({**rec, "charts": charts, "overfit_note": trainer._overfit_note(rec["metrics"])})

    @app.post("/models/activate")
    def activate():
        data = request.get_json(silent=True)
        run_id = data.get("run_id") if isinstance(data, dict) else None
        if not isinstance(run_id, str) or not run_id:
            return jsonify({"error": "Очікується {\"run_id\": \"...\"} або {\"run_id\": \"default\"}"}), 400
        if run_id != "default":
            try:
                trainer.artifact(run_id)
            except (FileNotFoundError, ValueError) as e:
                return jsonify({"error": str(e)}), 404
        trainer.set_active(run_id)
        cur["mtime"] = None   # перечитати при наступному запиті
        log.info("Активовано версію моделі %s", run_id)
        return jsonify({"status": "activated", "run_id": run_id})


def register_docs(app):
    @app.get("/openapi.json")
    def openapi():
        with open(os.path.join(app.root_path, "openapi.json"), encoding="utf-8") as f:
            return app.response_class(f.read(), mimetype="application/json")

    @app.get("/docs")
    def docs():
        return render_template("docs.html")


if __name__ == "__main__":
    create_app().run(
        host="0.0.0.0", port=int(os.getenv("PORT", 5000)),
        debug=os.getenv("FLASK_DEBUG") == "1",
    )
