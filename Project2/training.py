"""Навчання моделей прогнозу попиту з вебінтерфейсу / REST API.

Навчання займає 1–3 хвилини, тому виконується у фоновому потоці як «завдання» (job):
  POST /train              -> {"job_id": ...}
  GET  /train/jobs/<id>    -> {"status": "running" | "done" | "error", "stage": ..., "result": ...}

Валідація для часових рядів (без витоку майбутнього):
  * hold-out: останні 92 дні даних (як тестовий квартал у ноутбуці);
  * за бажанням — ще 1–3 фолди крос-валідації з розширюваним вікном (кожен по 92 дні перед hold-out).
Ознаки — ті самі, що в ноутбуці та сервісі (pipeline.build_features): лаги ≥ 92 дні, ковзні середні,
календар, prophet_base. Кожен запуск записується в models/registry/runs.jsonl, а модель — у
models/registry/<run_id>/ (той самий формат, що й models/: lgbm_model.txt, prophet_daily.csv, shares.csv, meta.json).
"""
import hashlib
import io
import json
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from pipeline import CATEGORICAL, FEATURES, HORIZON, build_features, fit_prophet, metrics, series_shares, smape

NO_PROPHET = [f for f in FEATURES if f != "prophet_base"]
TRAIN_FROM_OFFSET = pd.Timedelta(days=372)   # перший рік потрібен лише для лагів

P = lambda key, label, default, lo, hi, step, kind="int": {  # noqa: E731
    "key": key, "label": label, "default": default, "min": lo, "max": hi, "step": step, "type": kind}
CV = P("cv_folds", "Фолдів крос-валідації (0 = лише hold-out)", 0, 0, 3, 1)

ALGORITHMS = {
    "hybrid_lgbm": {"label": "Гібрид Prophet + LightGBM", "early_stopping": True, "activatable": True,
                    "note": "Фінальна модель проєкту: Prophet моделює мережу, LightGBM уточнює кожен ряд.",
                    "params": [P("n_estimators", "Кількість дерев", 600, 50, 3000, 50),
                               P("learning_rate", "Швидкість навчання", 0.05, 0.005, 0.3, 0.005, "float"),
                               P("num_leaves", "Кількість листків", 63, 4, 512, 1),
                               P("min_child_samples", "Мінімум записів у листку", 50, 1, 1000, 1), CV]},
    "lgbm": {"label": "LightGBM без Prophet", "early_stopping": True, "activatable": True,
             "note": "Лише лаги, ковзні середні та календар — без ознаки prophet_base.",
             "params": [P("n_estimators", "Кількість дерев", 600, 50, 3000, 50),
                        P("learning_rate", "Швидкість навчання", 0.05, 0.005, 0.3, 0.005, "float"),
                        P("num_leaves", "Кількість листків", 63, 4, 512, 1),
                        P("min_child_samples", "Мінімум записів у листку", 50, 1, 1000, 1), CV]},
    "hybrid_xgb": {"label": "Гібрид Prophet + XGBoost", "early_stopping": True, "activatable": False,
                   "note": "Для порівняння: сервіс обслуговує моделі LightGBM, тому цю версію активувати не можна.",
                   "params": [P("n_estimators", "Кількість дерев", 600, 50, 3000, 50),
                              P("learning_rate", "Швидкість навчання", 0.05, 0.005, 0.3, 0.005, "float"),
                              P("max_depth", "Глибина дерева", 8, 2, 16, 1), CV]},
    "prophet": {"label": "Prophet (top-down)", "early_stopping": False, "activatable": False,
                "note": "Бейзлайн: прогноз Prophet для мережі, розподілений на ряди за частками. Для порівняння.",
                "params": [P("changepoint_prior_scale", "Гнучкість тренду (changepoint_prior_scale)", 0.05, 0.001, 0.5, 0.005, "float"), CV]},
}


def parse_params(algo, raw):
    if algo not in ALGORITHMS:
        return None, [f"algorithm: дозволено {list(ALGORITHMS)}, отримано {algo!r}"]
    raw = raw or {}
    if not isinstance(raw, dict):
        return None, ["params: очікується JSON-об'єкт"]
    out, errors = {}, []
    for spec in ALGORITHMS[algo]["params"]:
        v = raw.get(spec["key"], spec["default"])
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            errors.append(f"{spec['key']}: очікується число, отримано {v!r}")
            continue
        if spec["type"] == "int":
            if float(v) != int(v):
                errors.append(f"{spec['key']}: очікується ціле число, отримано {v!r}")
                continue
            v = int(v)
        if not spec["min"] <= v <= spec["max"]:
            errors.append(f"{spec['key']}: має бути в межах [{spec['min']}, {spec['max']}], отримано {v!r}")
            continue
        out[spec["key"]] = float(v) if spec["type"] == "float" else v
    unknown = set(raw) - {s["key"] for s in ALGORITHMS[algo]["params"]}
    if unknown:
        errors.append(f"Невідомі гіперпараметри для {algo}: {sorted(unknown)}")
    return out, errors


METRIC_INFO = [
    {"key": "SMAPE, %", "label": "SMAPE, %", "better": "low"},
    {"key": "WAPE, %", "label": "WAPE, %", "better": "low"},
    {"key": "MAE", "label": "MAE", "better": "low"},
    {"key": "RMSE", "label": "RMSE", "better": "low", "table": False},
    {"key": "Bias, %", "label": "Bias, %", "better": "zero", "kpi": False, "compare": False, "table": False},
]


# ---------------------------------------------------------------- нові продажі з CSV
def validate_sales_csv(raw_bytes, last_date, n_stores, n_items):
    """CSV нових продажів -> (DataFrame, errors, warnings). Перевірки ті самі, що в POST /data/append."""
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as e:  # noqa: BLE001
        return None, [f"Не вдалося прочитати CSV: {e}"], []
    df.columns = [str(c).strip().lower() for c in df.columns]
    need = ["date", "store", "item", "sales"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        return None, [f"Відсутні колонки: {missing}. Потрібні: {need}"], []
    warnings = [f"Зайві колонки буде проігноровано: {[c for c in df.columns if c not in need]}"] if len(df.columns) > 4 else []
    df = df[need].copy()
    errors = []
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        errors.append(f"date: {int(df['date'].isna().sum())} некоректних дат (очікується РРРР-ММ-ДД)")
    for c in ["store", "item", "sales"]:
        conv = pd.to_numeric(df[c], errors="coerce")
        if conv.isna().any() or (conv % 1 != 0).any():
            errors.append(f"{c}: очікуються цілі числа")
        df[c] = conv
    if errors:
        return None, errors, warnings
    df = df.astype({"store": int, "item": int, "sales": int})
    if (df.sales < 0).any():
        errors.append("sales: продажі не можуть бути від'ємними")
    if not df.store.between(1, n_stores).all() or not df.item.between(1, n_items).all():
        errors.append(f"store має бути 1–{n_stores}, item — 1–{n_items}")
    if (df.date <= last_date).any():
        errors.append(f"Дати мають бути після останнього дня даних ({last_date.date()})")
    if df.duplicated(["date", "store", "item"]).any():
        errors.append("Є дублікати (date, store, item)")
    days = sorted(df.date.unique())
    expected = pd.date_range(last_date + pd.Timedelta(days=1), periods=len(days), freq="D")
    if not errors and list(pd.DatetimeIndex(days)) != list(expected):
        errors.append(f"Дні мають іти поспіль, починаючи з {expected[0].date()}")
    counts = df.groupby("date").size()
    if (counts != n_stores * n_items).any():
        errors.append(f"Для кожного дня потрібні всі {n_stores * n_items} рядів «магазин × товар»")
    return df.sort_values(["date", "store", "item"]).reset_index(drop=True), errors, warnings


def preview(df, name, dataset_id, warnings=(), upload_id=None):
    head = df.head(8).assign(date=lambda d: d.date.dt.strftime("%Y-%m-%d"))
    counts, edges = np.histogram(df.sales, bins=16)
    out = {
        "dataset_id": dataset_id, "name": name, "n_rows": int(len(df)), "n_cols": int(df.shape[1]),
        "columns": [{"name": c, "dtype": str(df[c].dtype), "missing": int(df[c].isna().sum()),
                     "unique": int(df[c].nunique())} for c in df.columns],
        "head_columns": list(head.columns),
        "head": [[(v.item() if hasattr(v, "item") else v) for v in row] for row in head.itertuples(index=False)],
        "target": {"name": "sales", "label": "Продажі ряду за день", "kind": "numeric",
                   "chart_title": f"Розподіл денних продажів · {df.date.min().date()} — {df.date.max().date()}",
                   "summary": {k: float(v) for k, v in df.sales.describe()[["min", "50%", "mean", "max"]].items()},
                   "hist": {"counts": counts.tolist(), "edges": edges.tolist()}},
        "warnings": list(warnings),
    }
    if upload_id:
        out["upload_id"] = upload_id
    return out


# ---------------------------------------------------------------- навчання
class Trainer:
    def __init__(self, base_dir, models_dir, new_sales_path, registry_dir=None, uploads_dir=None):
        self.base = Path(base_dir)
        self.models_dir = Path(models_dir)
        self.new_sales_path = Path(new_sales_path)
        self.registry = Path(registry_dir) if registry_dir else self.models_dir / "registry"
        self.uploads = Path(uploads_dir) if uploads_dir else self.base / "data" / "uploads"
        self.lock = threading.Lock()
        self.jobs = {}
        self._data_cache = (None, None)

    # -------- дані
    def load_data(self):
        """data/train.csv + нові продажі, додані через /data/append (кеш за часом зміни файлів)."""
        train_path = self.base / "data" / "train.csv"
        if not train_path.exists():
            raise FileNotFoundError("data/train.csv не знайдено — без історії навчання неможливе")
        key = (train_path.stat().st_mtime, self.new_sales_path.stat().st_mtime if self.new_sales_path.exists() else 0)
        if self._data_cache[0] == key:
            return self._data_cache[1]
        df = pd.read_csv(train_path, parse_dates=["date"])
        if self.new_sales_path.exists():
            new = pd.read_csv(self.new_sales_path, parse_dates=["date"])
            df = pd.concat([df, new[new.date > df.date.max()]], ignore_index=True)
        self._data_cache = (key, df)
        return df

    def dataset_name(self, df):
        extra = " + додані продажі" if self.new_sales_path.exists() else ""
        return f"train.csv{extra} ({df.date.min().date()} — {df.date.max().date()})"

    def save_upload(self, df):
        upload_id = uuid.uuid4().hex[:12]
        self.uploads.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.uploads / f"{upload_id}.csv", index=False)
        return upload_id

    def load_upload(self, upload_id):
        if not str(upload_id).isalnum():
            raise ValueError("Некоректний upload_id")
        path = self.uploads / f"{upload_id}.csv"
        if not path.exists():
            raise FileNotFoundError("Завантажений файл не знайдено, завантажте CSV ще раз")
        return pd.read_csv(path, parse_dates=["date"]), path

    # -------- завдання
    def start(self, algo, params, early_stopping):
        with self.lock:
            if any(j["status"] == "running" for j in self.jobs.values()):
                raise RuntimeError("Інше навчання ще триває — дочекайтеся його завершення")
            job_id = uuid.uuid4().hex[:10]
            self.jobs[job_id] = {"job_id": job_id, "status": "running", "stage": "Підготовка даних", "started": time.time()}
        threading.Thread(target=self._run, args=(job_id, algo, params, early_stopping), daemon=True).start()
        return job_id

    def job(self, job_id):
        j = self.jobs.get(job_id)
        if j is None:
            return None
        return {k: v for k, v in j.items() if k != "started"} | {"elapsed_s": round(time.time() - j["started"], 1)}

    def _stage(self, job_id, text):
        self.jobs[job_id]["stage"] = text

    def _run(self, job_id, algo, params, early_stopping):
        try:
            result = self.train(algo, params, early_stopping, lambda s: self._stage(job_id, s))
            self.jobs[job_id].update(status="done", stage="Готово", result=result)
        except Exception as e:  # noqa: BLE001 — помилку показуємо користувачу
            traceback.print_exc()
            self.jobs[job_id].update(status="error", error="Помилка навчання", details=[str(e)])

    # -------- одне навчання + оцінка
    def _frame(self, df, cutoff, algo, cps, until=None):
        until = until or df.date.max() + pd.Timedelta(days=HORIZON + 5)
        dates = pd.DataFrame({"ds": pd.date_range(df.date.min(), until)})
        if algo != "lgbm":
            tot = df[df.date < cutoff].groupby("date").sales.sum().reset_index().rename(columns={"date": "ds", "sales": "y"})
            fc = fit_prophet(tot, changepoint_prior_scale=cps).predict(dates)
        else:
            fc = dates.assign(yhat=0.0)   # без Prophet: prophet_base не використовується моделлю
        shares = series_shares(df, cutoff - pd.Timedelta(days=1))
        masked = df.copy()
        masked.loc[masked.date >= cutoff, "sales"] = np.nan
        F = build_features(masked, fc[["ds", "yhat"]], shares)
        F = F.merge(df.rename(columns={"sales": "y"}), on=["date", "store", "item"])
        return F, fc, shares

    def _fit(self, algo, p, tr, n_estimators=None):
        feats = NO_PROPHET if algo == "lgbm" else FEATURES
        if algo in ("hybrid_lgbm", "lgbm"):
            m = lgb.LGBMRegressor(n_estimators=n_estimators or p["n_estimators"], learning_rate=p["learning_rate"],
                                  num_leaves=p["num_leaves"], min_child_samples=p["min_child_samples"],
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, objective="l1",
                                  verbose=-1, n_jobs=2, random_state=42, deterministic=True)
            return m.fit(tr[feats], tr.y, categorical_feature=CATEGORICAL), feats
        if algo == "hybrid_xgb":
            import xgboost as xgb
            m = xgb.XGBRegressor(n_estimators=n_estimators or p["n_estimators"], learning_rate=p["learning_rate"],
                                 max_depth=p["max_depth"], subsample=0.8, colsample_bytree=0.8,
                                 objective="reg:absoluteerror", tree_method="hist", n_jobs=2, random_state=42)
            return m.fit(tr[feats], tr.y), feats
        return None, feats

    def _best_iteration(self, algo, p, tr):
        """Рання зупинка: останні 92 дні train — валідація за часом, 50 раундів без покращення."""
        split = tr.date.max() - pd.Timedelta(days=HORIZON - 1)
        a, v = tr[tr.date < split], tr[tr.date >= split]
        feats = NO_PROPHET if algo == "lgbm" else FEATURES
        if algo == "hybrid_xgb":
            import xgboost as xgb
            m = xgb.XGBRegressor(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], max_depth=p["max_depth"],
                                 subsample=0.8, colsample_bytree=0.8, objective="reg:absoluteerror", tree_method="hist",
                                 n_jobs=2, random_state=42, early_stopping_rounds=50)
            m.fit(a[feats], a.y, eval_set=[(v[feats], v.y)], verbose=False)
            return int(m.best_iteration) + 1
        m = lgb.LGBMRegressor(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], num_leaves=p["num_leaves"],
                              min_child_samples=p["min_child_samples"], subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, objective="l1", verbose=-1, n_jobs=2, random_state=42, deterministic=True)
        m.fit(a[feats], a.y, eval_set=[(v[feats], v.y)], categorical_feature=CATEGORICAL,
              callbacks=[lgb.early_stopping(50, verbose=False)])
        return int(m.best_iteration_ or p["n_estimators"])

    def _evaluate(self, df, cutoff, algo, p, n_est, stage, label):
        stage(f"{label}: Prophet і ознаки")
        F, fc, shares = self._frame(df, cutoff, algo, p.get("changepoint_prior_scale", 0.05))
        train_from = df.date.min() + TRAIN_FROM_OFFSET
        tr = F[(F.date >= train_from) & (F.date < cutoff)]
        va = F[(F.date >= cutoff) & (F.date < cutoff + pd.Timedelta(days=HORIZON))]
        if algo == "prophet":
            return tr.prophet_base.values, va.prophet_base.values, tr, va, None, None
        if n_est == "auto":
            stage(f"{label}: рання зупинка")
            n_est = self._best_iteration(algo, p, tr)
        stage(f"{label}: навчання моделі на {len(tr):,} рядках".replace(",", " "))
        model, feats = self._fit(algo, p, tr, n_est)
        return (np.clip(model.predict(tr[feats]), 0, None), np.clip(model.predict(va[feats]), 0, None),
                tr, va, model, n_est)

    def train(self, algo, params, early_stopping, stage=lambda s: None):
        t0 = time.time()
        df = self.load_data()
        ds_name = self.dataset_name(df)
        last = df.date.max()
        test_start = last - pd.Timedelta(days=HORIZON - 1)
        n_est = "auto" if early_stopping and ALGORITHMS[algo]["early_stopping"] else None

        # крос-валідація (за бажанням): фолди по 92 дні перед hold-out
        cv_rows = []
        k = params.get("cv_folds", 0)
        for i in range(k, 0, -1):
            cut = test_start - pd.Timedelta(days=HORIZON * i)
            _, p_va, _, va, _, _ = self._evaluate(df, cut, algo, params, n_est, stage, f"Фолд {k - i + 1}/{k}")
            cv_rows.append(metrics(va.y, p_va))

        p_tr, p_te, tr, te, model, best_iter = self._evaluate(df, test_start, algo, params, n_est, stage, "Hold-out (останні 92 дні)")
        res = {"train": metrics(tr.y, p_tr), "test": metrics(te.y, p_te)}
        if cv_rows:
            res["cv"] = {key: float(np.mean([r[key] for r in cv_rows])) for key in cv_rows[0]}
            res["cv"]["SMAPE, % std"] = float(np.std([r["SMAPE, %"] for r in cv_rows]))
        chain_a = te.groupby("date").y.sum()
        chain_p = pd.Series(p_te, index=te.index).groupby(te.date).sum()
        chain = metrics(chain_a.values, chain_p.values)

        # інтервали 80% з помилок hold-out на трьох рівнях агрегації
        te = te.assign(pred=p_te)
        def q(a, p):
            r = (a / np.clip(p, 1e-9, None))
            r = r[np.isfinite(r)]
            return {"low": float(np.quantile(r, 0.1)), "high": float(np.quantile(r, 0.9))}
        st = te.groupby(["date", "store"])[["y", "pred"]].sum()
        intervals = {"item": q(te.y.values, te.pred.values), "store": q(st.y.values, st.pred.values),
                     "chain": q(chain_a.values, chain_p.values)}

        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        label = ALGORITHMS[algo]["label"] + (f" + рання зупинка" if best_iter and early_stopping else "")
        activatable = ALGORITHMS[algo]["activatable"]
        charts = self._charts(te, chain_a, chain_p, model, algo)
        run_dir = self.registry / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        if activatable:   # фінальна модель на всіх даних — у форматі, який читає сервіс
            stage("Фінальна модель на всіх даних")
            F, fc, shares = self._frame(df, last + pd.Timedelta(days=1), algo, params.get("changepoint_prior_scale", 0.05),
                                        until=last + pd.Timedelta(days=366))
            final, _ = self._fit(algo, params, F[F.date >= df.date.min() + TRAIN_FROM_OFFSET], best_iter)
            final.booster_.save_model(str(run_dir / "lgbm_model.txt"))
            fc[["ds", "yhat"]].to_csv(run_dir / "prophet_daily.csv", index=False)
            shares.to_csv(run_dir / "shares.csv", index=False)

        meta = {"model_name": f"{label} · {run_id}", "run_id": run_id, "algorithm": algo, "params": params,
                "best_iteration": best_iter, "metrics_test": res["test"], "metrics_test_chain": chain,
                "intervals": intervals, "trained_at": datetime.now().isoformat(timespec="seconds"),
                "train_period": [str(df.date.min().date()), str(last.date())],
                "holdout": [str(test_start.date()), str(last.date())], "activatable": activatable, "charts": charts}
        (run_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        record = {
            "run_id": run_id, "created_at": meta["trained_at"], "algorithm": algo, "algorithm_label": label,
            "params": params, "early_stopping": bool(best_iter and early_stopping), "best_iteration": best_iter,
            "dataset": {"id": "builtin", "name": ds_name, "n_rows": int(len(df)),
                        "sha256": hashlib.sha256(pd.util.hash_pandas_object(df.tail(1000)).values.tobytes()).hexdigest()[:12]},
            "split": {"train": int(len(tr)), "test": int(len(te)),
                      "cv": f"hold-out за часом {test_start.date()} — {last.date()}" + (f" + {k} фолди walk-forward" if k else "")},
            "metrics": res, "metrics_chain": chain, "activatable": activatable,
            "duration_s": round(time.time() - t0, 1),
        }
        with self.lock:
            with open(self.registry / "runs.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return self.decorate(record, charts)

    @staticmethod
    def decorate(record, charts):
        m = record["metrics"]
        gap = m["test"]["SMAPE, %"] - m["train"]["SMAPE, %"]
        note = (f"Ознаки перенавчання: SMAPE на train {m['train']['SMAPE, %']:.2f}% проти {m['test']['SMAPE, %']:.2f}% на hold-out."
                if gap > 2 else
                f"Перенавчання немає: SMAPE train {m['train']['SMAPE, %']:.2f}%, hold-out {m['test']['SMAPE, %']:.2f}%.")
        c = record["metrics_chain"]
        extra = [{"label": "SMAPE для продажів мережі за день", "value": f"{c['SMAPE, %']:.2f}%"},
                 {"label": "Зсув (Bias) мережі", "value": f"{c['Bias, %']:+.2f}%"},
                 {"label": "Рядків train / hold-out", "value": f"{record['split']['train']:,} / {record['split']['test']:,}".replace(",", " ")}]
        if record.get("best_iteration"):
            extra.append({"label": "Кількість дерев після ранньої зупинки", "value": str(record["best_iteration"])})
        out = {**record, "charts": charts, "overfit_note": note, "extra": extra}
        if not record.get("activatable", True):
            out["activatable_note"] = ALGORITHMS[record["algorithm"]]["note"]
        return out

    @staticmethod
    def _charts(te, chain_a, chain_p, model, algo):
        h = te.assign(h=(te.date - te.date.min()).dt.days + 1).groupby("h").apply(
            lambda g: smape(g.y, g.pred), include_groups=False)
        charts = [
            {"type": "line", "title": "Hold-out: продажі мережі за день", "subtitle": "Факт і прогноз моделі для суми всіх 500 рядів.",
             "labels": [str(d.date()) for d in chain_a.index], "y_label": "одиниць",
             "series": [{"name": "Факт", "values": [int(v) for v in chain_a.values]},
                        {"name": "Прогноз", "values": [round(float(v), 1) for v in chain_p.values]}]},
            {"type": "bar", "title": "SMAPE за горизонтом прогнозу", "subtitle": "Похибка для 1-го, 2-го … 92-го дня наперед.",
             "labels": [str(i) for i in h.index], "values": [round(float(v), 2) for v in h.values], "y_label": "SMAPE, %"},
        ]
        if model is not None and hasattr(model, "feature_importances_"):
            names = list(getattr(model, "feature_name_", None) or getattr(model, "feature_names_in_", []))
            imp = np.asarray(getattr(model, "booster_", None).feature_importance("gain") if hasattr(model, "booster_")
                             else model.feature_importances_, dtype=float)
            order = np.argsort(imp)[::-1][:12]
            charts.append({"type": "bar", "title": "Важливість ознак (частка gain)", "subtitle": "12 найважливіших ознак.",
                           "labels": [names[i] for i in order], "values": [round(float(imp[i] / imp.sum() * 100), 2) for i in order],
                           "y_label": "%"})
        return charts

    # -------- реєстр
    def runs(self):
        path = self.registry / "runs.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()][::-1]

    def run(self, run_id):
        return next((r for r in self.runs() if r["run_id"] == run_id), None)

    def run_dir(self, run_id):
        if not str(run_id).replace("-", "").isalnum():
            raise ValueError("Некоректний run_id")
        d = self.registry / run_id
        if not (d / "meta.json").exists():
            raise FileNotFoundError(f"Версію моделі {run_id} не знайдено")
        return d

    def active_id(self):
        path = self.registry / "active.json"
        return json.loads(path.read_text(encoding="utf-8")).get("run_id", "default") if path.exists() else "default"

    def set_active(self, run_id):
        self.registry.mkdir(parents=True, exist_ok=True)
        (self.registry / "active.json").write_text(
            json.dumps({"run_id": run_id, "activated_at": datetime.now().isoformat(timespec="seconds")}), encoding="utf-8")

    def active_mtime(self):
        path = self.registry / "active.json"
        return path.stat().st_mtime if path.exists() else 0.0
