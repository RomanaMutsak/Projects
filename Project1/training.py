"""Навчання моделей з вебінтерфейсу / REST API: дані, алгоритми, валідація, реєстр версій.

Використовується Flask-застосунком (app.py):
  GET  /train/options        алгоритми, гіперпараметри, доступні датасети
  POST /data/upload          завантажити CSV → перевірка → попередній перегляд
  GET  /data/preview         попередній перегляд датасету
  POST /train                навчити модель (5-fold CV на train + оцінка на тесті)
  GET  /models               журнал експериментів (усі запуски) + активна модель
  GET  /models/<run_id>      деталі запуску (метрики, графіки)
  POST /models/activate      зробити версію моделі активною (або повернути модель з ноутбука)

Схема валідації та ознаки ті самі, що в ноутбуці: train/test 80/20 (random_state=42),
KFold(5) на train, ціль log(price), інтервал — 10/90 перцентилі OOF-відношень «факт/прогноз».
"""
import hashlib
import io
import json
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_COLUMNS, INPUT_COLUMNS, NUMERIC_COLS, engineer_features

TARGET = "price"
RANDOM_STATE = 42
MIN_ROWS = 60
BUILTIN = {"id": "builtin", "name": "Housing.csv (вбудований датасет, 545 будинків)", "file": "Housing.csv"}

# ---------------------------------------------------------------- алгоритми та гіперпараметри
P = lambda key, label, default, lo, hi, step, kind="int": {  # noqa: E731
    "key": key, "label": label, "default": default, "min": lo, "max": hi, "step": step, "type": kind}

ALGORITHMS = {
    "ridge": {"label": "Ridge (лінійна регресія)", "early_stopping": False, "params": [
        P("alpha", "alpha (сила L2-регуляризації)", 1.0, 0.001, 1000, 0.1, "float")]},
    "random_forest": {"label": "Random Forest", "early_stopping": False, "params": [
        P("n_estimators", "Кількість дерев", 300, 10, 1500, 10),
        P("max_depth", "Максимальна глибина (0 = без обмеження)", 12, 0, 40, 1),
        P("min_samples_leaf", "Мінімум записів у листку", 2, 1, 50, 1),
        P("max_features", "Частка ознак на розбиття", 1.0, 0.1, 1.0, 0.05, "float")]},
    "xgboost": {"label": "XGBoost", "early_stopping": True, "params": [
        P("n_estimators", "Кількість дерев", 400, 10, 3000, 10),
        P("learning_rate", "Швидкість навчання", 0.03, 0.001, 0.5, 0.005, "float"),
        P("max_depth", "Глибина дерева", 3, 1, 12, 1),
        P("subsample", "Частка рядків (subsample)", 0.8, 0.3, 1.0, 0.05, "float"),
        P("reg_lambda", "L2-регуляризація (lambda)", 1.0, 0.0, 50, 0.5, "float")]},
    "lightgbm": {"label": "LightGBM", "early_stopping": True, "params": [
        P("n_estimators", "Кількість дерев", 400, 10, 3000, 10),
        P("learning_rate", "Швидкість навчання", 0.03, 0.001, 0.5, 0.005, "float"),
        P("num_leaves", "Кількість листків", 15, 2, 256, 1),
        P("min_child_samples", "Мінімум записів у листку", 15, 1, 200, 1),
        P("subsample", "Частка рядків (subsample)", 0.8, 0.3, 1.0, 0.05, "float")]},
    "ensemble": {"label": "Ансамбль XGBoost + LightGBM", "early_stopping": False, "params": [
        P("n_estimators", "Кількість дерев у кожній моделі", 400, 10, 3000, 10),
        P("learning_rate", "Швидкість навчання", 0.03, 0.001, 0.5, 0.005, "float"),
        P("max_depth", "Глибина дерев XGBoost", 4, 1, 12, 1),
        P("num_leaves", "Листків у LightGBM", 15, 2, 256, 1)]},
}


def _wrap(est):
    return TransformedTargetRegressor(regressor=est, func=np.log1p, inverse_func=np.expm1)


def _xgb(p, n=None):
    return xgb.XGBRegressor(n_estimators=n or p["n_estimators"], learning_rate=p["learning_rate"],
                            max_depth=p["max_depth"], subsample=p.get("subsample", 0.8),
                            colsample_bytree=0.8, reg_lambda=p.get("reg_lambda", 1.0),
                            n_jobs=2, random_state=RANDOM_STATE)


def _lgb(p, n=None):
    return lgb.LGBMRegressor(n_estimators=n or p["n_estimators"], learning_rate=p["learning_rate"],
                             num_leaves=p["num_leaves"], min_child_samples=p.get("min_child_samples", 15),
                             subsample=p.get("subsample", 0.8), subsample_freq=1, colsample_bytree=0.8,
                             verbose=-1, n_jobs=2, random_state=RANDOM_STATE)


def build_model(algo, p, n_estimators=None):
    if algo == "ridge":
        return _wrap(make_pipeline(StandardScaler(), Ridge(alpha=p["alpha"])))
    if algo == "random_forest":
        return _wrap(RandomForestRegressor(
            n_estimators=p["n_estimators"], max_depth=p["max_depth"] or None,
            min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
            n_jobs=2, random_state=RANDOM_STATE))
    if algo == "xgboost":
        return _wrap(_xgb(p, n_estimators))
    if algo == "lightgbm":
        return _wrap(_lgb(p, n_estimators))
    if algo == "ensemble":
        return VotingRegressor([("xgb", _wrap(_xgb({**p, "subsample": 0.8}))),
                                ("lgbm", _wrap(_lgb({**p, "min_child_samples": 15})))])
    raise ValueError(f"Невідомий алгоритм: {algo}")


def parse_params(algo, raw):
    """Перевіряє гіперпараметри за схемою. -> (params, errors)."""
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


# ---------------------------------------------------------------- метрики
def regression_metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "MAE": float(mean_absolute_error(y, p)),
        "R2": float(r2_score(y, p)),
        "MAPE, %": float(mean_absolute_percentage_error(y, p) * 100),
        "у межах ±10%, %": float(np.mean(np.abs(p - y) / y <= 0.10) * 100),
    }


METRIC_INFO = [  # порядок і підписи для інтерфейсу; better: "low" — менше краще
    {"key": "RMSE", "label": "RMSE", "better": "low", "money": True},
    {"key": "MAE", "label": "MAE", "better": "low", "money": True, "table": False},
    {"key": "R2", "label": "R²", "better": "high"},
    {"key": "MAPE, %", "label": "MAPE, %", "better": "low"},
    {"key": "у межах ±10%, %", "label": "у межах ±10%, %", "better": "high", "table": False},
]


# ---------------------------------------------------------------- дані
def validate_frame(df):
    """-> (очищений DataFrame, список помилок, список попереджень)."""
    errors, warnings = [], []
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in INPUT_COLUMNS + [TARGET] if c not in df.columns]
    if missing:
        return None, [f"Відсутні обов'язкові колонки: {missing}. Потрібні: {INPUT_COLUMNS + [TARGET]}"], []
    extra = [c for c in df.columns if c not in INPUT_COLUMNS + [TARGET]]
    if extra:
        warnings.append(f"Зайві колонки буде проігноровано: {extra}")
    df = df[INPUT_COLUMNS + [TARGET]]
    for col in NUMERIC_COLS + [TARGET]:
        conv = pd.to_numeric(df[col], errors="coerce")
        bad = int(conv.isna().sum() - df[col].isna().sum())
        if bad:
            errors.append(f"{col}: {bad} нечислових значень")
        df[col] = conv
    n_na = int(df.isna().any(axis=1).sum())
    if n_na:
        warnings.append(f"Рядків із пропусками: {n_na} — їх буде видалено")
        df = df.dropna()
    if (df[TARGET] <= 0).any():
        errors.append(f"{TARGET}: ціна має бути додатною ({int((df[TARGET] <= 0).sum())} рядків ≤ 0)")
    if (df["area"] <= 0).any():
        errors.append("area: площа має бути додатною")
    n_dup = int(df.duplicated().sum())
    if n_dup:
        warnings.append(f"Дублікатів рядків: {n_dup} (залишено)")
    try:
        engineer_features(df)
    except ValueError as e:
        errors.append(str(e))
    if len(df) < MIN_ROWS:
        errors.append(f"Замало рядків для навчання: {len(df)} (потрібно щонайменше {MIN_ROWS})")
    return df.reset_index(drop=True), errors, warnings


def preview(df, name, dataset_id, warnings=()):
    head = df.head(8)
    counts, edges = np.histogram(df[TARGET], bins=16)
    return {
        "dataset_id": dataset_id, "name": name, "n_rows": int(len(df)), "n_cols": int(df.shape[1]),
        "columns": [{"name": c, "dtype": str(df[c].dtype), "missing": int(df[c].isna().sum()),
                     "unique": int(df[c].nunique())} for c in df.columns],
        "head_columns": list(head.columns),
        "head": [[(v.item() if hasattr(v, "item") else v) for v in row] for row in head.itertuples(index=False)],
        "target": {"name": TARGET, "label": "Ціна", "kind": "numeric",
                   "summary": {k: float(v) for k, v in df[TARGET].describe()[["min", "50%", "mean", "max"]].items()},
                   "hist": {"counts": counts.tolist(), "edges": edges.tolist()}},
        "warnings": list(warnings),
    }


class Trainer:
    """Реєстр датасетів, запусків і версій моделей. Безпечний для кількох gunicorn-воркерів:
    стан зберігається у файлах models/registry/ (runs.jsonl, active.json, <run_id>.pkl)."""

    def __init__(self, base_dir, registry_dir=None, uploads_dir=None):
        self.base = Path(base_dir)
        self.registry = Path(registry_dir) if registry_dir else self.base / "models" / "registry"
        self.uploads = Path(uploads_dir) if uploads_dir else self.base / "data" / "uploads"
        self.lock = threading.Lock()

    # -------- датасети
    def load_dataset(self, dataset_id):
        if dataset_id in (None, "", "builtin"):
            path, name = self.base / BUILTIN["file"], BUILTIN["name"]
            if not path.exists():
                raise FileNotFoundError("Вбудований датасет Housing.csv не знайдено")
        else:
            if not str(dataset_id).isalnum():
                raise ValueError("Некоректний dataset_id")
            path = self.uploads / f"{dataset_id}.csv"
            if not path.exists():
                raise FileNotFoundError(f"Датасет {dataset_id} не знайдено. Завантажте CSV ще раз.")
            meta = json.loads((self.uploads / f"{dataset_id}.json").read_text(encoding="utf-8"))
            name = meta["name"]
        df, errors, warnings = validate_frame(pd.read_csv(path))
        if errors:
            raise ValueError("; ".join(errors))
        return df, name, warnings, hashlib.sha256(path.read_bytes()).hexdigest()[:12]

    def upload(self, filename, raw_bytes):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes))
        except Exception as e:  # noqa: BLE001 — будь-яка помилка парсингу = невалідний файл
            return None, [f"Не вдалося прочитати CSV: {e}"]
        clean, errors, warnings = validate_frame(df)
        if errors:
            return None, errors
        dataset_id = uuid.uuid4().hex[:12]
        self.uploads.mkdir(parents=True, exist_ok=True)
        clean.to_csv(self.uploads / f"{dataset_id}.csv", index=False)
        name = f"{Path(filename or 'upload.csv').name} (завантажено)"
        (self.uploads / f"{dataset_id}.json").write_text(
            json.dumps({"name": name, "uploaded_at": datetime.now().isoformat(timespec="seconds")},
                       ensure_ascii=False), encoding="utf-8")
        return preview(clean, name, dataset_id, warnings), []

    def datasets(self):
        out = [{"id": "builtin", "name": BUILTIN["name"]}]
        if self.uploads.exists():
            for meta in sorted(self.uploads.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
                out.append({"id": meta.stem, "name": json.loads(meta.read_text(encoding="utf-8"))["name"]})
        return out

    # -------- навчання
    def _best_iteration(self, algo, p, X, y):
        """Рання зупинка: 15% train як валідація, зупинка після 50 раундів без покращення."""
        Xa, Xv, ya, yv = train_test_split(X, np.log1p(y), test_size=0.15, random_state=RANDOM_STATE)
        if algo == "xgboost":
            m = _xgb(p)
            m.set_params(early_stopping_rounds=50)
            m.fit(Xa, ya, eval_set=[(Xv, yv)], verbose=False)
            return int(m.best_iteration) + 1
        m = _lgb(p)
        m.fit(Xa, ya, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False)])
        return int(m.best_iteration_ or p["n_estimators"])

    def train(self, dataset_id, algo, params, early_stopping=False):
        t0 = time.time()
        df, ds_name, _, ds_hash = self.load_dataset(dataset_id)
        X, y = engineer_features(df), df[TARGET].astype(float)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

        best_iter = None
        if early_stopping and ALGORITHMS[algo]["early_stopping"]:
            best_iter = self._best_iteration(algo, params, X_tr, y_tr)
        model = build_model(algo, params, best_iter)

        cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        oof = np.zeros(len(y_tr))
        fold_metrics = []
        for f, v in cv.split(X_tr):
            m = clone(model).fit(X_tr.iloc[f], y_tr.iloc[f])
            oof[v] = m.predict(X_tr.iloc[v])
            fold_metrics.append(regression_metrics(y_tr.iloc[v], oof[v]))
        cv_metrics = {k: float(np.mean([fm[k] for fm in fold_metrics])) for k in fold_metrics[0]}
        cv_metrics["RMSE std"] = float(np.std([fm["RMSE"] for fm in fold_metrics]))

        model.fit(X_tr, y_tr)
        p_tr, p_te = model.predict(X_tr), model.predict(X_te)
        metrics = {"train": regression_metrics(y_tr, p_tr), "cv": cv_metrics, "test": regression_metrics(y_te, p_te)}
        ratio = y_tr.values / oof
        low, high = (float(v) for v in np.quantile(ratio, [0.10, 0.90]))
        coverage = float(np.mean((y_te.values >= p_te * low) & (y_te.values <= p_te * high)) * 100)

        # фінальна версія для розгортання — донавчена на всіх даних (як у ноутбуці)
        final = clone(model).fit(X, y)
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        label = ALGORITHMS[algo]["label"] + (" + рання зупинка" if best_iter else "")
        charts = self._charts(y_te.values, p_te, y_tr.values, p_tr)
        artifact = {
            "model": final, "model_name": f"{label} · {run_id}", "feature_columns": FEATURE_COLUMNS,
            "interval": {"level": 0.8, "low_ratio": low, "high_ratio": high},
            "metrics_test": metrics["test"], "trained_at": datetime.now().isoformat(timespec="seconds"),
            "n_rows": int(len(df)), "run_id": run_id, "charts": charts,
        }
        record = {
            "run_id": run_id, "created_at": artifact["trained_at"], "algorithm": algo, "algorithm_label": label,
            "params": params, "early_stopping": bool(best_iter), "best_iteration": best_iter,
            "dataset": {"id": dataset_id or "builtin", "name": ds_name, "n_rows": int(len(df)), "sha256": ds_hash},
            "split": {"train": int(len(y_tr)), "test": int(len(y_te)), "cv": "KFold(5, shuffle, random_state=42)"},
            "metrics": metrics, "interval": {"low": low, "high": high, "test_coverage, %": coverage},
            "duration_s": round(time.time() - t0, 1),
        }
        with self.lock:
            self.registry.mkdir(parents=True, exist_ok=True)
            joblib.dump(artifact, self.registry / f"{run_id}.pkl")
            with open(self.registry / "runs.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return {**record, "charts": charts, "overfit_note": self._overfit_note(metrics)}

    @staticmethod
    def _overfit_note(m):
        gap = m["train"]["R2"] - m["test"]["R2"]
        if gap > 0.15:
            return f"Ознаки перенавчання: R² на train {m['train']['R2']:.2f} проти {m['test']['R2']:.2f} на тесті."
        return f"Сильного перенавчання немає: R² train {m['train']['R2']:.2f}, тест {m['test']['R2']:.2f}."

    @staticmethod
    def _charts(y_te, p_te, y_tr, p_tr):
        rel = (p_te - y_te) / y_te * 100
        counts, edges = np.histogram(np.clip(rel, -80, 80), bins=np.arange(-80, 81, 10))
        lo, hi = float(min(y_te.min(), p_te.min())), float(max(y_te.max(), p_te.max()))
        return [
            {"type": "scatter", "title": "Факт vs прогноз (тестова вибірка)",
             "subtitle": "Кожна точка — будинок; пунктир — ідеальний прогноз.", "x_label": "Факт", "y_label": "Прогноз",
             "money": True, "diagonal": [lo, hi],
             "series": [{"name": "Тест", "points": [[float(a), float(b)] for a, b in zip(y_te, p_te)]},
                        {"name": "Train", "points": [[float(a), float(b)] for a, b in zip(y_tr, p_tr)], "faint": True}]},
            {"type": "bar", "title": "Розподіл відносних похибок (тест)",
             "subtitle": "(прогноз − факт) / факт, %; праворуч — переоцінка.",
             "labels": [f"{int(a)}…{int(b)}" for a, b in zip(edges[:-1], edges[1:])],
             "values": counts.tolist(), "y_label": "Будинків"},
        ]

    # -------- реєстр
    def runs(self):
        path = self.registry / "runs.jsonl"
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out[::-1]

    def run(self, run_id):
        return next((r for r in self.runs() if r["run_id"] == run_id), None)

    def artifact(self, run_id):
        if not str(run_id).replace("-", "").isalnum():
            raise ValueError("Некоректний run_id")
        path = self.registry / f"{run_id}.pkl"
        if not path.exists():
            raise FileNotFoundError(f"Версію моделі {run_id} не знайдено")
        return joblib.load(path)

    def active_id(self):
        path = self.registry / "active.json"
        if not path.exists():
            return "default"
        return json.loads(path.read_text(encoding="utf-8")).get("run_id", "default")

    def set_active(self, run_id):
        with self.lock:
            self.registry.mkdir(parents=True, exist_ok=True)
            (self.registry / "active.json").write_text(
                json.dumps({"run_id": run_id, "activated_at": datetime.now().isoformat(timespec="seconds")}),
                encoding="utf-8")

    def active_mtime(self):
        path = self.registry / "active.json"
        return path.stat().st_mtime if path.exists() else 0.0
