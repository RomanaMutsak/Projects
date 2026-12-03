"""Медична інженерія ознак — спільна для ноутбука (навчання) та Flask API (прогноз).

Один і той самий код використовується в обох місцях, щоб уникнути training/serving skew.
Ціль (HeartDisease) тут не використовується — витоку даних немає.
"""
import numpy as np
import pandas as pd

TARGET = "HeartDisease"

NUMERIC_COLS = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
CATEGORIES = {
    "Sex": ["M", "F"],
    "ChestPainType": ["ASY", "NAP", "ATA", "TA"],
    "RestingECG": ["Normal", "ST", "LVH"],
    "ExerciseAngina": ["N", "Y"],
    "ST_Slope": ["Up", "Flat", "Down"],
}
BINARY_NUMERIC = ["FastingBS"]  # 0/1: цукор натще > 120 мг/дл

INPUT_COLUMNS = ["Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol", "FastingBS",
                 "RestingECG", "MaxHR", "ExerciseAngina", "Oldpeak", "ST_Slope"]

# Остаточний порядок ознак для моделі
FEATURE_COLUMNS = (
    ["Age", "RestingBP", "Cholesterol", "chol_missing", "FastingBS", "MaxHR", "Oldpeak",
     "Sex_M", "ExerciseAngina_Y"]
    + [f"ChestPainType_{v}" for v in CATEGORIES["ChestPainType"]]
    + [f"RestingECG_{v}" for v in CATEGORIES["RestingECG"]]
    + [f"ST_Slope_{v}" for v in CATEGORIES["ST_Slope"]]
    + ["bp_category", "chol_category", "hr_pct_max", "risk_score"]
)

# Яка вхідна ознака «відповідає» за кожну модельну ознаку — щоб пояснення
# (SHAP-внески) показувати пацієнту в термінах того, що він ввів.
FEATURE_GROUPS = {
    "Age": "Age", "RestingBP": "RestingBP", "bp_category": "RestingBP",
    "Cholesterol": "Cholesterol", "chol_missing": "Cholesterol", "chol_category": "Cholesterol",
    "FastingBS": "FastingBS", "MaxHR": "MaxHR", "hr_pct_max": "MaxHR", "Oldpeak": "Oldpeak",
    "Sex_M": "Sex", "ExerciseAngina_Y": "ExerciseAngina", "risk_score": "risk_score",
    **{f"ChestPainType_{v}": "ChestPainType" for v in CATEGORIES["ChestPainType"]},
    **{f"RestingECG_{v}": "RestingECG" for v in CATEGORIES["RestingECG"]},
    **{f"ST_Slope_{v}": "ST_Slope" for v in CATEGORIES["ST_Slope"]},
}


def create_medical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Сирі медичні показники -> числова матриця ознак у фіксованому порядку FEATURE_COLUMNS.

    * Cholesterol = 0 та RestingBP = 0 у датасеті означають «не виміряно» -> NaN
      (бустинги працюють з NaN напряму; для лінійних моделей — імп'ютер у пайплайні).
    * Категорії тиску та холестерину — за клінічними порогами (як у лістингу 8 програми курсу).
    * risk_score — комбінований індекс ризику. У датасеті немає BMI, тому замість
      «BMI > 30» використано цукор натще (FastingBS) — інший класичний метаболічний чинник.
    """
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Відсутні колонки: {missing}")

    raw = df[INPUT_COLUMNS].copy()
    for col in NUMERIC_COLS + BINARY_NUMERIC:
        raw[col] = pd.to_numeric(raw[col], errors="raise").astype(float)
    for col, allowed in CATEGORIES.items():
        raw[col] = raw[col].astype(str).str.strip()
        unknown = set(raw[col]) - set(allowed)
        if unknown:
            raise ValueError(f"{col}: невідомі значення {sorted(unknown)}; дозволено {allowed}")

    out = pd.DataFrame(index=raw.index)
    out["Age"] = raw["Age"]
    out["RestingBP"] = raw["RestingBP"].replace(0, np.nan)
    out["Cholesterol"] = raw["Cholesterol"].replace(0, np.nan)
    out["chol_missing"] = out["Cholesterol"].isna().astype(int)
    out["FastingBS"] = raw["FastingBS"]
    out["MaxHR"] = raw["MaxHR"]
    out["Oldpeak"] = raw["Oldpeak"]
    out["Sex_M"] = (raw["Sex"] == "M").astype(int)
    out["ExerciseAngina_Y"] = (raw["ExerciseAngina"] == "Y").astype(int)
    for col in ["ChestPainType", "RestingECG", "ST_Slope"]:
        for v in CATEGORIES[col]:
            out[f"{col}_{v}"] = (raw[col] == v).astype(int)

    # Категорії тиску: <120 норма, 120–139 підвищений, 140–179 гіпертензія, ≥180 криза
    out["bp_category"] = pd.cut(out["RestingBP"], bins=[0, 120, 140, 180, 400],
                                labels=False, right=False).astype(float)
    # Категорії холестерину: <200 бажаний, 200–239 пограничний, ≥240 високий
    out["chol_category"] = pd.cut(out["Cholesterol"], bins=[0, 200, 240, 1000],
                                  labels=False, right=False).astype(float)
    # Частка від вікової максимальної ЧСС (формула 220 − вік)
    out["hr_pct_max"] = out["MaxHR"] / (220 - out["Age"])
    # Комбінований індекс ризику (NaN-показники не додають балів)
    out["risk_score"] = (
        (out["Age"] > 50).astype(int) * 2
        + (out["RestingBP"] > 140).astype(int) * 2
        + (out["Cholesterol"] > 240).astype(int) * 1.5
        + (out["FastingBS"] == 1).astype(int) * 1.5
    )
    return out[FEATURE_COLUMNS]
