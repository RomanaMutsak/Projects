"""Flask REST API + веб-дашборд прогнозування попиту для мережі магазинів.

Запуск (розробка):   python app.py              -> http://localhost:5000
Запуск (prod):       gunicorn --bind 0.0.0.0:5000 "app:create_app()"

Ендпоінти
---------
GET  /                   веб-дашборд (прогноз, аналіз даних, якість моделі, API)
GET  /health             стан сервісу
GET  /model/info         модель, період навчання, метрики, інтервали
GET  /api/dashboard      дані для графіків (з ноутбука)
POST /forecast           прогноз продажів на 1–92 дні для магазину/товару або їх сукупності
POST /data/append        додати нові фактичні продажі -> прогнози автоматично оновлюються
                         ({"rows": [...]} або демо {"simulate_days": 7})
POST /data/reset         видалити додані продажі, повернутися до вихідних даних
POST /model/reload       перечитати модель з диска (після retrain.py)
"""
import json
import logging
import os
import threading
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from pipeline import HORIZON, forecast_series

MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))
NEW_SALES_PATH = Path(os.getenv("NEW_SALES_PATH", "data/new_sales.csv"))
HISTORY_DAYS = 182          # скільки днів історії повертати для графіка

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("demand-api")


class ForecastService:
    """Тримає модель, історію продажів і готовий прогноз на HORIZON днів для всіх рядів."""

    def __init__(self, models_dir: Path, new_sales_path: Path):
        self.models_dir, self.new_sales_path = Path(models_dir), Path(new_sales_path)
        self.lock = threading.Lock()
        self.load()

    def load(self):
        d = self.models_dir
        if not (d / "lgbm_model.txt").exists():
            raise FileNotFoundError(f"Модель не знайдено в {d}. Спочатку запустіть ноутбук demand_forecasting.ipynb.")
        self.meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self.booster = lgb.Booster(model_file=str(d / "lgbm_model.txt"))
        self.prophet = pd.read_csv(d / "prophet_daily.csv", parse_dates=["ds"])[["ds", "yhat"]]
        self.shares = pd.read_csv(d / "shares.csv")
        hist = pd.read_csv(d / "history_tail.csv.gz", parse_dates=["date"])
        if self.new_sales_path.exists():
            new = pd.read_csv(self.new_sales_path, parse_dates=["date"])
            hist = pd.concat([hist, new[new.date > hist.date.max()]], ignore_index=True)
        self.history = hist.sort_values(["date", "store", "item"]).reset_index(drop=True)
        self.stores = sorted(self.history.store.unique().tolist())
        self.items = sorted(self.history.item.unique().tolist())
        dash = d / "dashboard_data.json"
        self.dashboard = json.loads(dash.read_text(encoding="utf-8")) if dash.exists() else None
        self._recompute()
        log.info("Модель %s завантажено; останній день даних %s", self.meta["model_name"], self.last_date.date())

    def _recompute(self):
        self.last_date = self.history.date.max()
        self.fc = forecast_series(self.booster, self.history, self.prophet, self.shares,
                                  self.stores, self.items, HORIZON)

    # ---------------------------------------------------------------- прогноз
    def forecast(self, store, item, horizon):
        fc, hist = self.fc, self.history
        if store != "all":
            fc, hist = fc[fc.store == store], hist[hist.store == store]
        if item != "all":
            fc, hist = fc[fc.item == item], hist[hist.item == item]
        start = self.last_date + pd.Timedelta(days=1)
        end = start + pd.Timedelta(days=horizon - 1)
        fc = fc[fc.date <= end]
        daily = fc.groupby("date").forecast.sum()
        level = "item" if store != "all" and item != "all" else ("chain" if store == "all" and item == "all" else "store")
        iv = self.meta["intervals"][level]
        h = hist.groupby("date").sales.sum()
        recent = h[h.index > self.last_date - pd.Timedelta(days=HISTORY_DAYS)]
        ly = h.reindex(daily.index - pd.Timedelta(days=364))
        out = {
            "selection": {"store": store, "item": item},
            "horizon": horizon, "start": str(start.date()), "end": str(end.date()),
            "dates": [str(x.date()) for x in daily.index],
            "forecast": [round(float(v), 1) for v in daily.values],
            "low": [round(float(v) * iv["low"], 1) for v in daily.values],
            "high": [round(float(v) * iv["high"], 1) for v in daily.values],
            "total": round(float(daily.sum())),
            "total_low": round(float(daily.sum()) * iv["low"]),
            "total_high": round(float(daily.sum()) * iv["high"]),
            "last_year": {"dates": [str(x.date()) for x in ly.index], "sales": [None if pd.isna(v) else int(v) for v in ly.values],
                          "total": int(ly.sum())},
            "history": {"dates": [str(x.date()) for x in recent.index], "sales": [int(v) for v in recent.values]},
            "interval": {"level": 0.8, "aggregation": level, "low_ratio": iv["low"], "high_ratio": iv["high"]},
            "model": self.meta["model_name"],
        }
        if item == "all":
            by = fc.groupby("item").forecast.sum().sort_values(ascending=False)
            out["by_item"] = [{"item": int(k), "total": round(float(v))} for k, v in by.items()]
        if store == "all":
            by = fc.groupby("store").forecast.sum().sort_values(ascending=False)
            out["by_store"] = [{"store": int(k), "total": round(float(v))} for k, v in by.items()]
        return out

    # ---------------------------------------------------------------- оновлення даних
    def append(self, rows):
        new = pd.DataFrame(rows)
        new["date"] = pd.to_datetime(new["date"])
        new = new[["date", "store", "item", "sales"]].astype({"store": int, "item": int, "sales": int})
        with self.lock:
            last = self.last_date
            if (new.date <= last).any():
                raise ValueError(f"Дати мають бути після останнього дня даних ({last.date()})")
            if new.duplicated(["date", "store", "item"]).any():
                raise ValueError("Є дублікати (date, store, item)")
            days = sorted(new.date.unique())
            expected = pd.date_range(last + pd.Timedelta(days=1), periods=len(days), freq="D")
            if list(pd.DatetimeIndex(days)) != list(expected):
                raise ValueError(f"Дні мають іти поспіль, починаючи з {expected[0].date()}")
            n_series = len(self.stores) * len(self.items)
            counts = new.groupby("date").size()
            incomplete = counts[counts != n_series]
            if len(incomplete):
                raise ValueError(f"Для кожного дня потрібні всі {n_series} рядів «магазин × товар»; "
                                 f"неповні дні: {[str(d.date()) for d in incomplete.index]}")
            self.history = pd.concat([self.history, new], ignore_index=True)
            self.new_sales_path.parent.mkdir(parents=True, exist_ok=True)
            new.to_csv(self.new_sales_path, mode="a", header=not self.new_sales_path.exists(), index=False)
            self._recompute()
        return {"added_rows": int(len(new)), "added_days": len(days), "last_date": str(self.last_date.date()),
                "forecast_start": str((self.last_date + pd.Timedelta(days=1)).date()),
                "appended_total": self.appended_days()}

    def simulate_rows(self, days, seed=None):
        """Демо: «фактичні» продажі на наступні days днів = поточний прогноз + пуассонівський шум."""
        rng = np.random.default_rng(seed)
        fc = self.fc[self.fc.date <= self.last_date + pd.Timedelta(days=days)]
        sales = rng.poisson(fc.forecast.clip(lower=0).to_numpy())
        return [{"date": str(d.date()), "store": int(s), "item": int(i), "sales": int(v)}
                for d, s, i, v in zip(fc.date, fc.store, fc.item, sales)]

    def appended_days(self):
        if not self.new_sales_path.exists():
            return 0
        return int(pd.read_csv(self.new_sales_path, usecols=["date"]).date.nunique())

    def reset(self):
        with self.lock:
            if self.new_sales_path.exists():
                self.new_sales_path.unlink()
            self.load()


def _parse_target(value, allowed, name):
    if value is None or value == "all":
        return "all", None
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return None, f"{name}: очікується число або \"all\", отримано {value!r}"
    try:
        v = int(value)
    except ValueError:
        return None, f"{name}: очікується число або \"all\", отримано {value!r}"
    if v not in allowed:
        return None, f"{name}: допустимі значення {allowed[0]}–{allowed[-1]} або \"all\", отримано {value!r}"
    return v, None


def create_app(models_dir=None, new_sales_path=None):
    app = Flask(__name__)
    app.json.ensure_ascii = False
    svc = ForecastService(models_dir or MODELS_DIR, new_sales_path or NEW_SALES_PATH)
    app.config["service"] = svc

    @app.get("/")
    def index():
        return render_template("index.html", model_name=svc.meta["model_name"])

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model": svc.meta["model_name"], "last_date": str(svc.last_date.date()),
                        "appended_days": svc.appended_days()})

    @app.get("/model/info")
    def model_info():
        m = svc.meta
        return jsonify({
            "model": m["model_name"], "trained_at": m["trained_at"], "train_period": m["train_period"],
            "data_last_date": str(svc.last_date.date()), "horizon_max": HORIZON,
            "metrics_test": m["metrics_test"], "metrics_test_chain": m["metrics_test_chain"],
            "intervals": m["intervals"], "stores": svc.stores, "items": [svc.items[0], svc.items[-1]],
        })

    @app.get("/api/dashboard")
    def dashboard():
        if svc.dashboard is None:
            return jsonify({"error": "Дані для дашборду відсутні. Запустіть ноутбук."}), 404
        return jsonify(svc.dashboard)

    @app.post("/forecast")
    def forecast():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Тіло запиту має бути JSON-об'єктом"}), 400
        errors = []
        store, e1 = _parse_target(data.get("store", "all"), svc.stores, "store")
        item, e2 = _parse_target(data.get("item", "all"), svc.items, "item")
        errors += [e for e in (e1, e2) if e]
        h = data.get("horizon", 30)
        if isinstance(h, bool) or not isinstance(h, int) or not 1 <= h <= HORIZON:
            errors.append(f"horizon: ціле число від 1 до {HORIZON}, отримано {h!r}")
        if errors:
            return jsonify({"error": "Невалідний запит", "details": errors}), 400
        try:
            return jsonify(svc.forecast(store, item, h))
        except Exception:
            log.exception("Помилка прогнозу")
            return jsonify({"error": "Внутрішня помилка сервера"}), 500

    @app.post("/data/append")
    def append():
        data = request.get_json(silent=True)
        if isinstance(data, dict) and "simulate_days" in data:
            n = data["simulate_days"]
            if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 31:
                return jsonify({"error": "Невалідний запит", "details": ["simulate_days: ціле число від 1 до 31"]}), 400
            data = {"rows": svc.simulate_rows(n, data.get("seed"))}
        rows = data.get("rows") if isinstance(data, dict) else None
        if not isinstance(rows, list) or not rows:
            return jsonify({"error": "Очікується {\"rows\": [{date, store, item, sales}, ...]} або {\"simulate_days\": 7}"}), 400
        bad = [i for i, r in enumerate(rows) if not isinstance(r, dict) or not {"date", "store", "item", "sales"} <= set(r)]
        if bad:
            return jsonify({"error": "Невалідні рядки", "details": [f"рядок {i}: потрібні поля date, store, item, sales" for i in bad[:10]]}), 400
        try:
            result = svc.append(rows)
        except (ValueError, TypeError) as e:
            return jsonify({"error": "Невалідні дані", "details": [str(e)]}), 400
        log.info("Додано %s рядків, прогноз оновлено з %s", result["added_rows"], result["forecast_start"])
        return jsonify(result)

    @app.post("/data/reset")
    def reset():
        svc.reset()
        return jsonify({"status": "reset", "last_date": str(svc.last_date.date())})

    @app.post("/model/reload")
    def reload():
        with svc.lock:
            svc.load()
        return jsonify({"status": "reloaded", "model": svc.meta["model_name"], "trained_at": svc.meta["trained_at"]})

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), debug=os.getenv("FLASK_DEBUG") == "1")
