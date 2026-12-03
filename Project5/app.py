"""Flask REST API + веб-дашборд для оцінки ризику серцево-судинного захворювання.

Запуск (розробка):   python app.py              -> http://localhost:5000
Запуск (prod):       gunicorn --bind 0.0.0.0:5000 "app:create_app()"

Ендпоінти
---------
GET  /                  веб-дашборд (оцінка ризику, аналіз даних, якість моделі, API)
GET  /health            перевірка стану сервісу
GET  /model/info        модель, поріг, клінічні метрики
GET  /api/dashboard     дані для графіків (з ноутбука)
POST /predict/risk      ймовірність хвороби, рівень ризику, рішення скринінгу + SHAP-пояснення
POST /predict/whatif    як зміниться ризик при зміні показників

⚠️ Навчальний прототип. Не є медичним виробом і не замінює консультацію лікаря.
"""
import json
import logging
import os

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from explain import group_contributions, make_explainer, shap_values
from features import CATEGORIES, INPUT_COLUMNS, create_medical_features

DEFAULT_MODEL_PATH = os.getenv("MODEL_PATH", "models/disease_model.pkl")

# (мінімум, максимум, чи має бути цілим) — фізіологічно правдоподібні межі
LIMITS = {
    "Age": (18, 100, True),
    "RestingBP": (60, 250, True),
    "MaxHR": (50, 230, True),
    "Oldpeak": (-3.0, 7.0, False),
}
CHOL_LIMITS = (80, 700)  # Cholesterol: null або 0 = «не виміряно»

# Допустимі варіанти написання -> канонічне значення з датасету
ALIASES = {
    "Sex": {"m": "M", "male": "M", "f": "F", "female": "F"},
    "ChestPainType": {v.lower(): v for v in CATEGORIES["ChestPainType"]},
    "RestingECG": {v.lower(): v for v in CATEGORIES["RestingECG"]},
    "ExerciseAngina": {"y": "Y", "yes": "Y", "true": "Y", "1": "Y", "n": "N", "no": "N", "false": "N", "0": "N"},
    "ST_Slope": {v.lower(): v for v in CATEGORIES["ST_Slope"]},
}

WHATIF_NUMERIC = {
    "Age": list(range(28, 78, 2)),
    "MaxHR": list(range(60, 205, 6)),
    "RestingBP": list(range(90, 201, 5)),
    "Cholesterol": list(range(120, 561, 20)),
    "Oldpeak": [round(v, 1) for v in np.arange(-1.0, 5.01, 0.25)],
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("disease-api")


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate_payload(data):
    """Повертає (нормалізований_запит, список_помилок)."""
    errors, out = [], {}
    missing = [c for c in INPUT_COLUMNS if c not in data and c != "Cholesterol"]
    if missing:
        errors.append(f"Відсутні поля: {missing}")

    for col, (lo, hi, must_int) in LIMITS.items():
        if col not in data:
            continue
        v = data[col]
        if not _is_number(v):
            errors.append(f"{col}: очікується число, отримано {v!r}")
        elif must_int and float(v) != int(v):
            errors.append(f"{col}: очікується ціле число, отримано {v!r}")
        elif not lo <= v <= hi:
            errors.append(f"{col}: має бути в межах [{lo}, {hi}], отримано {v!r}")
        else:
            out[col] = v

    chol = data.get("Cholesterol")
    if chol is None or chol == 0:
        out["Cholesterol"] = 0  # невідомо -> features.py перетворить на NaN
    elif not _is_number(chol):
        errors.append(f"Cholesterol: очікується число або null, отримано {chol!r}")
    elif not CHOL_LIMITS[0] <= chol <= CHOL_LIMITS[1]:
        errors.append(f"Cholesterol: має бути в межах {list(CHOL_LIMITS)} або null, отримано {chol!r}")
    else:
        out["Cholesterol"] = chol

    if "FastingBS" in data:
        v = data["FastingBS"]
        mapping = {0: 0, 1: 1, False: 0, True: 1, "0": 0, "1": 1, "no": 0, "yes": 1}
        key = v.strip().lower() if isinstance(v, str) else v
        if key in mapping and not (isinstance(v, float) and v not in (0.0, 1.0)):
            out["FastingBS"] = mapping[key]
        else:
            errors.append(f"FastingBS: очікується 0/1, отримано {v!r}")

    for col, aliases in ALIASES.items():
        if col not in data:
            continue
        canon = aliases.get(str(data[col]).strip().lower())
        if canon is None:
            errors.append(f"{col}: дозволено {CATEGORIES[col]}, отримано {data[col]!r}")
        else:
            out[col] = canon
    return out, errors


def _clean_nan(obj):
    """NaN/Infinity не є валідним JSON для браузера -> null."""
    if isinstance(obj, dict):
        return {k: _clean_nan(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_nan(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def risk_level(p, threshold):
    if p >= 0.7:
        return {"code": "high", "label": "Високий ризик"}
    if p >= threshold:
        return {"code": "elevated", "label": "Підвищений ризик"}
    return {"code": "low", "label": "Низький ризик"}


def create_app(model_path=None):
    app = Flask(__name__)
    app.json.ensure_ascii = False

    path = model_path or DEFAULT_MODEL_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Файл моделі не знайдено: {path}. Спочатку запустіть ноутбук disease_prediction.ipynb.")
    artifact = joblib.load(path)
    model = artifact["model"]
    threshold = float(artifact["threshold"])
    explainer = make_explainer(model, artifact["background"])
    log.info("Модель завантажено: %s, поріг %.2f", artifact["model_name"], threshold)

    dash_path = os.path.join(os.path.dirname(path), "dashboard_data.json")
    dashboard = None
    if os.path.exists(dash_path):
        with open(dash_path, encoding="utf-8") as f:
            dashboard = _clean_nan(json.load(f))

    def proba(rows):
        return model.predict_proba(create_medical_features(pd.DataFrame(rows)))[:, 1]

    def parse():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return None, (jsonify({"error": "Тіло запиту має бути JSON-об'єктом"}), 400)
        clean, errors = validate_payload(data)
        if errors:
            return None, (jsonify({"error": "Невалідний запит", "details": errors}), 400)
        return clean, None

    @app.get("/")
    def index():
        return render_template("index.html", model_name=artifact["model_name"])

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model": artifact["model_name"]})

    @app.get("/model/info")
    def model_info():
        return jsonify({
            "model": artifact["model_name"],
            "trained_at": artifact["trained_at"],
            "threshold": threshold,
            "sensitivity_target": artifact["sens_target"],
            "metrics_test": artifact["metrics_test"],
            "input_fields": INPUT_COLUMNS,
            "disclaimer": "Навчальний прототип, не є медичним виробом.",
        })

    @app.get("/api/dashboard")
    def dashboard_data():
        if dashboard is None:
            return jsonify({"error": "Дані для дашборду відсутні. Запустіть ноутбук."}), 404
        return jsonify(dashboard)

    @app.post("/predict/risk")
    def predict_risk():
        clean, err = parse()
        if err:
            return err
        try:
            X = create_medical_features(pd.DataFrame([clean]))
            p = float(model.predict_proba(X)[0, 1])
            sv, base = shap_values(explainer, X)
            contrib = group_contributions(sv[0])
        except Exception:
            log.exception("Помилка під час прогнозу")
            return jsonify({"error": "Внутрішня помилка сервера"}), 500

        log.info("Ризик: %.3f", p)
        return jsonify({
            "probability": round(p, 4),
            "risk_level": risk_level(p, threshold),
            "screening_positive": p >= threshold,
            "threshold": threshold,
            "explanation": {
                "base_value": round(base, 4),
                "contributions": sorted(
                    [{"feature": k, "value": round(v, 4)} for k, v in contrib.items()],
                    key=lambda d: -abs(d["value"])),
            },
            "model": artifact["model_name"],
            "disclaimer": "Навчальний прототип, не є медичним виробом.",
        })

    @app.post("/predict/whatif")
    def predict_whatif():
        clean, err = parse()
        if err:
            return err
        rows, tags = [clean], [("base", None, None)]
        for col, values in WHATIF_NUMERIC.items():
            for v in values:
                rows.append(dict(clean, **{col: v}))
                tags.append(("numeric", col, v))
        for col, values in {**CATEGORIES, "FastingBS": [0, 1]}.items():
            for v in values:
                rows.append(dict(clean, **{col: v}))
                tags.append(("category", col, v))
        try:
            probs = proba(rows)
        except Exception:
            log.exception("Помилка what-if")
            return jsonify({"error": "Внутрішня помилка сервера"}), 500

        numeric = {c: [] for c in WHATIF_NUMERIC}
        categories = {c: [] for c in [*CATEGORIES, "FastingBS"]}
        for (kind, col, v), p in zip(tags[1:], probs[1:]):
            target = numeric if kind == "numeric" else categories
            target[col].append({"x": v, "y": round(float(p), 4)})
        return jsonify({"probability": round(float(probs[0]), 4), "threshold": threshold,
                        "numeric": numeric, "categories": categories})

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)),
                     debug=os.getenv("FLASK_DEBUG") == "1")
