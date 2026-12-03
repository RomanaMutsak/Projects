"""Автоматичне оновлення моделі на нових даних (для запуску за розкладом, напр. щотижня).

    python retrain.py                 # перенавчити на data/train.csv + data/new_sales.csv
    curl -X POST http://localhost:5000/model/reload   # сервіс підхопить нову модель без перезапуску

Що робить:
  1. об'єднує історичні продажі з новими, доданими через POST /data/append;
  2. перенавчає Prophet (тренд, сезонність, свята) на загальних продажах мережі;
  3. перераховує частки рядів і навчає LightGBM з параметрами з models/meta.json;
  4. зберігає артефакти в models/ (модель, прогноз Prophet, частки, історію, meta.json).
"""
import json
import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from pipeline import CATEGORICAL, FEATURES, build_features, fit_prophet, series_shares

MODELS = Path("models")
TRAIN_FROM_OFFSET = pd.Timedelta(days=372)   # перший рік потрібен лише для лагів


def main():
    t0 = time.time()
    df = pd.read_csv("data/train.csv", parse_dates=["date"])
    new_path = Path("data/new_sales.csv")
    if new_path.exists():
        new = pd.read_csv(new_path, parse_dates=["date"])
        df = pd.concat([df, new[new.date > df.date.max()]], ignore_index=True)
    last = df.date.max()
    print(f"Дані: {len(df):,} рядків, {df.date.min().date()} — {last.date()}")

    tot = df.groupby("date").sales.sum().reset_index().rename(columns={"date": "ds", "sales": "y"})
    prophet = fit_prophet(tot)
    fc = prophet.predict(pd.DataFrame({"ds": pd.date_range(df.date.min(), last + pd.Timedelta(days=366))}))
    shares = series_shares(df, last)
    F = build_features(df, fc[["ds", "yhat"]], shares)
    tr = F[F.date >= df.date.min() + TRAIN_FROM_OFFSET]

    meta = json.loads((MODELS / "meta.json").read_text(encoding="utf-8"))
    model = lgb.LGBMRegressor(**meta["params"]).fit(tr[FEATURES], tr.sales, categorical_feature=CATEGORICAL)

    model.booster_.save_model(str(MODELS / "lgbm_model.txt"))
    fc[["ds", "yhat", "yhat_lower", "yhat_upper", "trend", "weekly", "yearly"]].to_csv(MODELS / "prophet_daily.csv", index=False)
    shares.to_csv(MODELS / "shares.csv", index=False)
    df[df.date > last - pd.Timedelta(days=550)].to_csv(MODELS / "history_tail.csv.gz", index=False)
    meta["trained_at"] = datetime.now().isoformat(timespec="seconds")
    meta["train_period"] = [str(df.date.min().date()), str(last.date())]
    (MODELS / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Готово за {time.time() - t0:.0f} с. Перезавантажте модель: POST /model/reload")


if __name__ == "__main__":
    main()
