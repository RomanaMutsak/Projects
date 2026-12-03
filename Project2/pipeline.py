"""Спільна логіка прогнозування попиту: ознаки, Prophet, LightGBM, прогноз на горизонт.

Використовується і ноутбуком (навчання), і Flask API (прогноз), і retrain.py
(автоматичне оновлення моделі на нових даних), щоб уникнути training/serving skew.

Ідея гібридної моделі (за Лістингом 5 програми курсу):
  1. Prophet моделює тренд, тижневу й річну сезонність та свята для загальних продажів мережі;
  2. його прогноз розподіляється на кожну пару «магазин × товар» за історичною часткою —
     так отримуємо базовий прогноз `prophet_base` для кожного ряду;
  3. LightGBM уточнює базовий прогноз, використовуючи лаги, ковзні середні та календар.

Усі лаги та ковзні середні зсунуті щонайменше на HORIZON днів, тож ознаки для
будь-якого дня горизонту відомі в момент прогнозу (немає витоку майбутнього).
"""
import logging
import warnings

import numpy as np
import pandas as pd

HORIZON = 92                      # максимальний горизонт прогнозу, днів (≈ квартал)
LAGS = [92, 98, 105, 112, 182, 364, 371]
ROLL_WINDOWS = [7, 28, 91, 182]   # ковзні середні, зсунуті на HORIZON днів
FEATURES = (
    ["store", "item", "dayofweek", "month", "dayofyear", "weekofyear", "year", "is_weekend", "is_holiday"]
    + [f"lag_{l}" for l in LAGS]
    + [f"rmean_{w}" for w in ROLL_WINDOWS]
    + ["prophet_base"]
)
CATEGORICAL = ["store", "item"]


def us_holidays(years):
    """Федеральні свята США (датасет — продажі мережі в США)."""
    import holidays
    return {pd.Timestamp(d) for d in holidays.US(years=years)}


# ---------------------------------------------------------------- Prophet
def fit_prophet(daily_total: pd.DataFrame, changepoint_prior_scale: float = 0.05):
    """daily_total: колонки ds, y — сумарні продажі мережі за день."""
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    warnings.filterwarnings("ignore")
    from prophet import Prophet
    m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
                changepoint_prior_scale=changepoint_prior_scale, seasonality_mode="multiplicative")
    m.add_country_holidays(country_name="US")
    m.fit(daily_total)
    return m


def series_shares(df: pd.DataFrame, end_date, days=365) -> pd.DataFrame:
    """Частка кожного ряду «магазин × товар» у продажах мережі за останній рік до end_date."""
    recent = df[(df.date > pd.Timestamp(end_date) - pd.Timedelta(days=days)) & (df.date <= end_date)]
    s = recent.groupby(["store", "item"]).sales.sum()
    return (s / s.sum()).rename("share").reset_index()


# ---------------------------------------------------------------- ознаки
def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    d = df.date
    hol = us_holidays(range(d.dt.year.min(), d.dt.year.max() + 2))
    df["dayofweek"] = d.dt.dayofweek
    df["month"] = d.dt.month
    df["dayofyear"] = d.dt.dayofyear
    df["weekofyear"] = d.dt.isocalendar().week.astype(int)
    df["year"] = d.dt.year
    df["is_weekend"] = (df.dayofweek >= 5).astype(int)
    df["is_holiday"] = d.isin(hol).astype(int)
    return df


def build_features(df: pd.DataFrame, prophet_daily: pd.DataFrame, shares: pd.DataFrame) -> pd.DataFrame:
    """df: date, store, item, sales (sales = NaN для майбутніх дат).
    prophet_daily: ds, yhat — прогноз Prophet для загальних продажів мережі.
    Повертає df з усіма ознаками FEATURES (рядки, де ще немає лагів, мають NaN)."""
    df = df.sort_values(["store", "item", "date"]).reset_index(drop=True)
    g = df.groupby(["store", "item"], sort=False).sales
    for l in LAGS:
        df[f"lag_{l}"] = g.shift(l)
    shifted = g.shift(HORIZON)
    gs = shifted.groupby([df.store, df.item], sort=False)
    for w in ROLL_WINDOWS:
        df[f"rmean_{w}"] = gs.transform(lambda s: s.rolling(w, min_periods=1).mean())
    df = add_calendar(df)
    df = df.merge(prophet_daily.rename(columns={"ds": "date", "yhat": "prophet_total"})[["date", "prophet_total"]],
                  on="date", how="left")
    df = df.merge(shares, on=["store", "item"], how="left")
    df["prophet_base"] = df.prophet_total * df.share
    return df


def smape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    den = np.abs(y) + np.abs(p)
    out = np.where(den == 0, 0.0, 2 * np.abs(p - y) / np.where(den == 0, 1, den))
    return float(out.mean() * 100)


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {
        "SMAPE, %": smape(y, p),
        "WAPE, %": float(np.abs(p - y).sum() / y.sum() * 100),
        "MAE": float(np.abs(p - y).mean()),
        "RMSE": float(np.sqrt(((p - y) ** 2).mean())),
        "Bias, %": float((p.sum() - y.sum()) / y.sum() * 100),
    }


# ---------------------------------------------------------------- прогноз (для API)
def forecast_series(booster, history: pd.DataFrame, prophet_daily: pd.DataFrame, shares: pd.DataFrame,
                    stores, items, horizon: int) -> pd.DataFrame:
    """Прогноз на horizon днів після останньої дати history для вибраних магазинів/товарів."""
    horizon = int(min(max(horizon, 1), HORIZON))
    last = history.date.max()
    future_dates = pd.date_range(last + pd.Timedelta(days=1), periods=horizon, freq="D")
    need_from = last - pd.Timedelta(days=max(LAGS) + max(ROLL_WINDOWS) + 5)
    hist = history[(history.date > need_from) & history.store.isin(stores) & history.item.isin(items)]
    fut = pd.MultiIndex.from_product([future_dates, stores, items], names=["date", "store", "item"]).to_frame(index=False)
    fut["sales"] = np.nan
    full = build_features(pd.concat([hist, fut], ignore_index=True), prophet_daily, shares)
    full = full[full.date.isin(future_dates)].copy()
    # набір ознак беремо з самої моделі: гібрид використовує prophet_base, «LightGBM без Prophet» — ні
    full["forecast"] = np.clip(booster.predict(full[booster.feature_name()]), 0, None)
    return full[["date", "store", "item", "forecast", "prophet_base"]]
