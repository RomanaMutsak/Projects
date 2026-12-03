"""Спільна підготовка ознак для навчання (notebook) та для API.

Один і той самий код використовується і при тренуванні, і в сервісі,
щоб уникнути training/serving skew (розбіжності між навчанням і продом).
"""
import numpy as np
import pandas as pd

NUMERIC_COLS = ["area", "bedrooms", "bathrooms", "stories", "parking"]
BINARY_COLS = [
    "mainroad", "guestroom", "basement",
    "hotwaterheating", "airconditioning", "prefarea",
]
CATEGORICAL_COL = "furnishingstatus"
FURNISHING_VALUES = ["furnished", "semi-furnished", "unfurnished"]

# Колонки, які має містити запит / сирий датасет (без price)
INPUT_COLUMNS = NUMERIC_COLS + BINARY_COLS + [CATEGORICAL_COL]

# Остаточний порядок ознак, що подаються в модель
FEATURE_COLUMNS = (
    NUMERIC_COLS
    + BINARY_COLS
    + [f"furnishing_{v}" for v in FURNISHING_VALUES]
    + ["total_rooms", "area_per_bedroom", "log_area", "amenities_count"]
)

_TRUE = {"yes", "y", "true", "1"}
_FALSE = {"no", "n", "false", "0"}


def to_binary(value):
    """yes/no, true/false, 1/0 -> 1/0. Інакше ValueError."""
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
        return int(value)
    s = str(value).strip().lower()
    if s in _TRUE:
        return 1
    if s in _FALSE:
        return 0
    raise ValueError(f"Очікувалось yes/no, отримано: {value!r}")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Сирі колонки -> числова матриця ознак у фіксованому порядку FEATURE_COLUMNS.

    Ціль (price) тут НЕ використовується, тому витоку даних немає.
    """
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Відсутні колонки: {missing}")

    out = df[INPUT_COLUMNS].copy()

    # yes/no -> 0/1
    for col in BINARY_COLS:
        out[col] = out[col].map(to_binary)

    # числові
    out[NUMERIC_COLS] = out[NUMERIC_COLS].apply(pd.to_numeric, errors="raise")

    # one-hot для furnishingstatus з ФІКСОВАНИМ набором категорій
    furn = out[CATEGORICAL_COL].astype(str).str.strip().str.lower()
    unknown = set(furn) - set(FURNISHING_VALUES)
    if unknown:
        raise ValueError(
            f"Невідоме значення furnishingstatus: {sorted(unknown)}; "
            f"дозволено: {FURNISHING_VALUES}"
        )
    for v in FURNISHING_VALUES:
        out[f"furnishing_{v}"] = (furn == v).astype(int)
    out = out.drop(columns=CATEGORICAL_COL)

    # похідні ознаки
    out["total_rooms"] = out["bedrooms"] + out["bathrooms"]
    out["area_per_bedroom"] = out["area"] / out["bedrooms"].clip(lower=1)
    out["log_area"] = np.log1p(out["area"])
    out["amenities_count"] = out[
        ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning"]
    ].sum(axis=1)

    return out[FEATURE_COLUMNS]
