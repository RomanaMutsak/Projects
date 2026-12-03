"""Flask REST API + веб-дашборд для оцінки вартості нерухомості.

Запуск (розробка):   python app.py              -> http://localhost:5000
Запуск (prod):       gunicorn --bind 0.0.0.0:5000 "app:create_app()"

Ендпоінти
---------
GET  /                      веб-дашборд (калькулятор, аналіз даних, якість моделі)
GET  /health                перевірка стану сервісу
GET  /model/info            інформація про модель та її метрики
GET  /api/dashboard         дані для графіків (EDA, порівняння моделей, важливість ознак)
POST /predict/price         прогноз ціни + 80% інтервал
POST /predict/sensitivity   аналіз «що, якщо»: як зміниться ціна при зміні характеристик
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


def create_app(model_path=None, dashboard_path=None):
    app = Flask(__name__)
    app.json.ensure_ascii = False  # читабельні українські повідомлення

    path = model_path or DEFAULT_MODEL_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Файл моделі не знайдено: {path}. Спочатку запустіть ноутбук "
            "house_price_prediction.ipynb, щоб навчити та зберегти модель."
        )
    artifact = joblib.load(path)
    model = artifact["model"]
    interval = artifact["interval"]
    log.info("Модель завантажено: %s", artifact["model_name"])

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
        return model.predict(engineer_features(pd.DataFrame(rows)))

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
        return render_template("index.html", model_name=artifact["model_name"])

    # ---------- службові ----------
    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model": artifact["model_name"]})

    @app.get("/model/info")
    def model_info():
        return jsonify({
            "model": artifact["model_name"],
            "trained_at": artifact["trained_at"],
            "metrics_test": artifact["metrics_test"],
            "input_fields": INPUT_COLUMNS,
            "interval_level": interval["level"],
        })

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
        return jsonify({
            "predicted_price": round(price),
            "price_range": {
                "min": round(price * interval["low_ratio"]),
                "max": round(price * interval["high_ratio"]),
                "level": interval["level"],
            },
            "model": artifact["model_name"],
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

    return app


if __name__ == "__main__":
    create_app().run(
        host="0.0.0.0", port=int(os.getenv("PORT", 5000)),
        debug=os.getenv("FLASK_DEBUG") == "1",
    )
