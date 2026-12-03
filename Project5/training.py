"""Навчання моделей з вебінтерфейсу / REST API: дані, алгоритми, валідація, клінічний поріг, реєстр версій.

Ендпоінти (реєструє app.py): GET /train/options, POST /data/upload, GET /data/preview, POST /train,
GET /models, GET /models/<run_id>, POST /models/activate.

Схема та сама, що в ноутбуці: стратифікований train/test 80/20 (random_state=42),
StratifiedKFold(5) на train, поріг скринінгу на out-of-fold прогнозах: чутливість ≥ 90%,
серед таких — максимальна специфічність.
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import CATEGORIES, FEATURE_COLUMNS, INPUT_COLUMNS, NUMERIC_COLS, TARGET, create_medical_features

RANDOM_STATE = 42
SENS_TARGET = 0.90
MIN_ROWS = 100
BUILTIN = {"id": "builtin", "name": "heart.csv (вбудований датасет, 918 пацієнтів)", "file": "heart.csv"}

P = lambda key, label, default, lo, hi, step, kind="int": {  # noqa: E731
    "key": key, "label": label, "default": default, "min": lo, "max": hi, "step": step, "type": kind}

ALGORITHMS = {
    "logreg": {"label": "Логістична регресія", "early_stopping": False, "activatable": False,
               "note": "Базова модель для порівняння. Активувати не можна: SHAP-пояснення в сервісі побудовані для дерев.",
               "params": [P("C", "C (обернена сила регуляризації)", 1.0, 0.001, 100, 0.1, "float")]},
    "random_forest": {"label": "Random Forest", "early_stopping": False, "params": [
        P("n_estimators", "Кількість дерев", 400, 10, 1500, 10),
        P("max_depth", "Максимальна глибина (0 = без обмеження)", 8, 0, 40, 1),
        P("min_samples_leaf", "Мінімум записів у листку", 3, 1, 50, 1)]},
    "xgboost": {"label": "XGBoost", "early_stopping": True, "params": [
        P("n_estimators", "Кількість дерев", 300, 10, 3000, 10),
        P("learning_rate", "Швидкість навчання", 0.03, 0.001, 0.5, 0.005, "float"),
        P("max_depth", "Глибина дерева", 3, 1, 12, 1),
        P("subsample", "Частка рядків (subsample)", 0.8, 0.3, 1.0, 0.05, "float"),
        P("reg_lambda", "L2-регуляризація (lambda)", 1.0, 0.0, 50, 0.5, "float")]},
    "lightgbm": {"label": "LightGBM", "early_stopping": True, "params": [
        P("n_estimators", "Кількість дерев", 200, 10, 3000, 10),
        P("learning_rate", "Швидкість навчання", 0.02, 0.001, 0.5, 0.005, "float"),
        P("num_leaves", "Кількість листків", 7, 2, 256, 1),
        P("min_child_samples", "Мінімум записів у листку", 10, 1, 200, 1),
        P("subsample", "Частка рядків (subsample)", 0.7, 0.3, 1.0, 0.05, "float")]},
}


def build_model(algo, p, n_estimators=None):
    if algo == "logreg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=p["C"], max_iter=2000))
    if algo == "random_forest":
        return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"] or None,
                                      min_samples_leaf=p["min_samples_leaf"], n_jobs=1, random_state=RANDOM_STATE)
    if algo == "xgboost":
        return xgb.XGBClassifier(n_estimators=n_estimators or p["n_estimators"], learning_rate=p["learning_rate"],
                                 max_depth=p["max_depth"], subsample=p["subsample"], colsample_bytree=0.8,
                                 reg_lambda=p["reg_lambda"], n_jobs=1, random_state=RANDOM_STATE)
    if algo == "lightgbm":
        return lgb.LGBMClassifier(n_estimators=n_estimators or p["n_estimators"], learning_rate=p["learning_rate"],
                                  num_leaves=p["num_leaves"], min_child_samples=p["min_child_samples"],
                                  subsample=p["subsample"], subsample_freq=1, colsample_bytree=1.0,
                                  verbose=-1, n_jobs=1, random_state=RANDOM_STATE)
    raise ValueError(f"Невідомий алгоритм: {algo}")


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


# ---------------------------------------------------------------- клінічні метрики
def clinical_metrics(y_true, proba, thr):
    y_true = np.asarray(y_true)
    pred = proba >= thr
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "ROC-AUC": float(roc_auc_score(y_true, proba)), "PR-AUC": float(average_precision_score(y_true, proba)),
        "Brier": float(brier_score_loss(y_true, proba)),
        "Чутливість": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "Специфічність": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "PPV": float(tp / (tp + fp)) if tp + fp else float("nan"),
        "NPV": float(tn / (tn + fn)) if tn + fn else float("nan"),
        "Accuracy": float((tp + tn) / len(y_true)), "F1": float(2 * tp / (2 * tp + fp + fn)),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


METRIC_INFO = [
    {"key": "ROC-AUC", "label": "ROC-AUC", "better": "high"},
    {"key": "PR-AUC", "label": "PR-AUC", "better": "high", "table": False},
    {"key": "Чутливість", "label": "Чутливість", "better": "high"},
    {"key": "Специфічність", "label": "Специфічність", "better": "high"},
    {"key": "Brier", "label": "Brier score", "better": "low"},
    {"key": "PPV", "label": "PPV", "better": "high", "kpi": False, "table": False},
    {"key": "NPV", "label": "NPV", "better": "high", "kpi": False, "table": False},
    {"key": "Accuracy", "label": "Accuracy", "better": "high", "kpi": False, "table": False},
    {"key": "F1", "label": "F1", "better": "high", "kpi": False, "table": False},
]


def choose_threshold(y, oof):
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    y = np.asarray(y)
    best, best_spec = 0.5, -1
    for t in grid:
        pred = oof >= t
        sens = np.sum(pred & (y == 1)) / max(np.sum(y == 1), 1)
        spec = np.sum(~pred & (y == 0)) / max(np.sum(y == 0), 1)
        if sens >= SENS_TARGET and spec + t * 1e-6 > best_spec:
            best, best_spec = float(t), spec + t * 1e-6
    return best


# ---------------------------------------------------------------- дані
def validate_frame(df):
    errors, warnings = [], []
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    need = INPUT_COLUMNS + [TARGET]
    missing = [c for c in need if c not in df.columns]
    if missing:
        return None, [f"Відсутні обов'язкові колонки: {missing}. Потрібні: {need}"], []
    extra = [c for c in df.columns if c not in need]
    if extra:
        warnings.append(f"Зайві колонки буде проігноровано: {extra}")
    df = df[need]
    for col in NUMERIC_COLS + ["FastingBS", TARGET]:
        conv = pd.to_numeric(df[col], errors="coerce")
        bad = int(conv.isna().sum() - df[col].isna().sum())
        if bad:
            errors.append(f"{col}: {bad} нечислових значень")
        df[col] = conv
    n_chol = int(df["Cholesterol"].isna().sum())
    if n_chol:
        warnings.append(f"Cholesterol: {n_chol} пропусків — вважаються «не виміряно» (як 0)")
        df["Cholesterol"] = df["Cholesterol"].fillna(0)
    n_na = int(df.isna().any(axis=1).sum())
    if n_na:
        warnings.append(f"Рядків із пропусками: {n_na} — їх буде видалено")
        df = df.dropna()
    for col in CATEGORIES:
        df[col] = df[col].astype(str).str.strip()
    if not set(df[TARGET].unique()) <= {0, 1}:
        errors.append(f"{TARGET}: дозволено лише 0 і 1")
    elif df[TARGET].value_counts().min() < 20 or df[TARGET].nunique() < 2:
        errors.append(f"{TARGET}: потрібно щонайменше по 20 записів кожного класу")
    for col, lo, hi in [("Age", 1, 120), ("MaxHR", 30, 250), ("Oldpeak", -10, 10)]:
        bad = int(((df[col] < lo) | (df[col] > hi)).sum())
        if bad:
            errors.append(f"{col}: {bad} значень поза межами [{lo}, {hi}]")
    try:
        create_medical_features(df)
    except ValueError as e:
        errors.append(str(e))
    if len(df) < MIN_ROWS:
        errors.append(f"Замало рядків для навчання: {len(df)} (потрібно щонайменше {MIN_ROWS})")
    n_dup = int(df.duplicated().sum())
    if n_dup:
        warnings.append(f"Дублікатів рядків: {n_dup} (залишено)")
    if not errors:
        df[TARGET] = df[TARGET].astype(int)
    return df.reset_index(drop=True), errors, warnings


def preview(df, name, dataset_id, warnings=()):
    head = df.head(8)
    pos = int(df[TARGET].sum())
    return {
        "dataset_id": dataset_id, "name": name, "n_rows": int(len(df)), "n_cols": int(df.shape[1]),
        "columns": [{"name": c, "dtype": str(df[c].dtype), "missing": int(df[c].isna().sum()),
                     "unique": int(df[c].nunique())} for c in df.columns],
        "head_columns": list(head.columns),
        "head": [[(v.item() if hasattr(v, "item") else v) for v in row] for row in head.itertuples(index=False)],
        "target": {"name": TARGET, "label": "Хвороба серця", "kind": "binary", "chart_title": "Баланс класів",
                   "summary": {"positive": pos, "positive_rate": pos / len(df)},
                   "counts": {"labels": ["0 — немає", "1 — є хвороба"], "values": [int(len(df) - pos), pos]}},
        "warnings": list(warnings),
    }


class Trainer:
    def __init__(self, base_dir, registry_dir=None, uploads_dir=None):
        self.base = Path(base_dir)
        self.registry = Path(registry_dir) if registry_dir else self.base / "models" / "registry"
        self.uploads = Path(uploads_dir) if uploads_dir else self.base / "data" / "uploads"
        self.lock = threading.Lock()

    def load_dataset(self, dataset_id):
        if dataset_id in (None, "", "builtin"):
            path, name = self.base / BUILTIN["file"], BUILTIN["name"]
            if not path.exists():
                raise FileNotFoundError("Вбудований датасет heart.csv не знайдено")
        else:
            if not str(dataset_id).isalnum():
                raise ValueError("Некоректний dataset_id")
            path = self.uploads / f"{dataset_id}.csv"
            if not path.exists():
                raise FileNotFoundError(f"Датасет {dataset_id} не знайдено. Завантажте CSV ще раз.")
            name = json.loads((self.uploads / f"{dataset_id}.json").read_text(encoding="utf-8"))["name"]
        df, errors, warnings = validate_frame(pd.read_csv(path))
        if errors:
            raise ValueError("; ".join(errors))
        return df, name, warnings, hashlib.sha256(path.read_bytes()).hexdigest()[:12]

    def upload(self, filename, raw_bytes):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes))
        except Exception as e:  # noqa: BLE001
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

    def _best_iteration(self, algo, p, X, y):
        Xa, Xv, ya, yv = train_test_split(X, y, test_size=0.15, stratify=y, random_state=RANDOM_STATE)
        m = build_model(algo, p)
        if algo == "xgboost":
            m.set_params(early_stopping_rounds=50, eval_metric="logloss")
            m.fit(Xa, ya, eval_set=[(Xv, yv)], verbose=False)
            return int(m.best_iteration) + 1
        m.fit(Xa, ya, eval_set=[(Xv, yv)], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(50, verbose=False)])
        return int(m.best_iteration_ or p["n_estimators"])

    def train(self, dataset_id, algo, params, early_stopping=False):
        t0 = time.time()
        df, ds_name, _, ds_hash = self.load_dataset(dataset_id)
        X, y = create_medical_features(df), df[TARGET].astype(int)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
        best_iter = None
        if early_stopping and ALGORITHMS[algo]["early_stopping"]:
            best_iter = self._best_iteration(algo, params, X_tr, y_tr)
        model = build_model(algo, params, best_iter)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        oof = np.zeros(len(y_tr))
        folds = []
        for f, v in cv.split(X_tr, y_tr):
            m = clone(model).fit(X_tr.iloc[f], y_tr.iloc[f])
            oof[v] = m.predict_proba(X_tr.iloc[v])[:, 1]
            folds.append({"ROC-AUC": roc_auc_score(y_tr.iloc[v], oof[v]),
                          "PR-AUC": average_precision_score(y_tr.iloc[v], oof[v]),
                          "Brier": brier_score_loss(y_tr.iloc[v], oof[v])})
        thr = choose_threshold(y_tr, oof)
        cv_metrics = clinical_metrics(y_tr, oof, thr)          # чутливість/специфічність — на OOF
        for k in ("ROC-AUC", "PR-AUC", "Brier"):                # ранжувальні метрики — середнє по фолдах
            cv_metrics[k] = float(np.mean([fm[k] for fm in folds]))
            cv_metrics[k + " std"] = float(np.std([fm[k] for fm in folds]))

        model.fit(X_tr, y_tr)
        p_tr, p_te = model.predict_proba(X_tr)[:, 1], model.predict_proba(X_te)[:, 1]
        metrics = {"train": clinical_metrics(y_tr, p_tr, thr), "cv": cv_metrics, "test": clinical_metrics(y_te, p_te, thr)}

        final = clone(model).fit(X, y)
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        label = ALGORITHMS[algo]["label"] + (" + рання зупинка" if best_iter else "")
        charts = self._charts(y_te.values, p_te, metrics["test"], thr)
        activatable = ALGORITHMS[algo].get("activatable", True)
        artifact = {
            "model": final, "model_name": f"{label} · {run_id}", "feature_columns": FEATURE_COLUMNS,
            "threshold": thr, "sens_target": SENS_TARGET, "background": X.sample(min(100, len(X)), random_state=RANDOM_STATE),
            "metrics_test": metrics["test"], "trained_at": datetime.now().isoformat(timespec="seconds"),
            "n_rows": int(len(df)), "run_id": run_id, "charts": charts, "activatable": activatable,
        }
        record = {
            "run_id": run_id, "created_at": artifact["trained_at"], "algorithm": algo, "algorithm_label": label,
            "params": params, "early_stopping": bool(best_iter), "best_iteration": best_iter,
            "dataset": {"id": dataset_id or "builtin", "name": ds_name, "n_rows": int(len(df)), "sha256": ds_hash},
            "split": {"train": int(len(y_tr)), "test": int(len(y_te)), "cv": "StratifiedKFold(5, shuffle, random_state=42)"},
            "metrics": metrics, "threshold": thr, "activatable": activatable,
            "duration_s": round(time.time() - t0, 1),
        }
        with self.lock:
            self.registry.mkdir(parents=True, exist_ok=True)
            joblib.dump(artifact, self.registry / f"{run_id}.pkl")
            with open(self.registry / "runs.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(_finite(record), ensure_ascii=False) + "\n")
        return self.decorate(record, charts)

    @staticmethod
    def decorate(record, charts):
        m = record["metrics"]
        gap = m["train"]["ROC-AUC"] - m["test"]["ROC-AUC"]
        note = (f"Ознаки перенавчання: ROC-AUC на train {m['train']['ROC-AUC']:.3f} проти {m['test']['ROC-AUC']:.3f} на тесті."
                if gap > 0.05 else
                f"Сильного перенавчання немає: ROC-AUC train {m['train']['ROC-AUC']:.3f}, тест {m['test']['ROC-AUC']:.3f}.")
        t = m["test"]
        extra = [
            {"label": "Поріг скринінгу (OOF: чутливість ≥ 90%)", "value": f"{record['threshold']:.2f}"},
            {"label": "Тест: виявлено хворих", "value": f"{t['TP']} з {t['TP'] + t['FN']} (пропущено {t['FN']})"},
            {"label": "Тест: хибні тривоги", "value": f"{t['FP']} з {t['FP'] + t['TN']} здорових"},
            {"label": "PPV / NPV (тест)", "value": f"{t['PPV']:.1%} / {t['NPV']:.1%}"},
            {"label": "Accuracy / F1 (тест)", "value": f"{t['Accuracy']:.1%} / {t['F1']:.3f}"},
        ]
        out = {**record, "charts": charts, "overfit_note": note, "extra": extra}
        if not record.get("activatable", True):
            out["activatable_note"] = ALGORITHMS[record["algorithm"]]["note"]
        return out

    @staticmethod
    def _charts(y_te, p_te, mt, thr):
        fpr, tpr, _ = roc_curve(y_te, p_te)
        bins = np.linspace(0, 1, 11)
        h0, _ = np.histogram(p_te[y_te == 0], bins=bins)
        h1, _ = np.histogram(p_te[y_te == 1], bins=bins)
        return [
            {"type": "xy", "title": "ROC-крива (тест)", "subtitle": f"Площа під кривою: {mt['ROC-AUC']:.3f}; пунктир — випадкове вгадування.",
             "x_label": "Частка хибних тривог (1 − специфічність)", "y_label": "Чутливість",
             "series": [{"name": "Модель", "points": [[float(a), float(b)] for a, b in zip(fpr, tpr)]},
                        {"name": "Випадково", "points": [[0, 0], [1, 1]], "dashed": True}]},
            {"type": "confusion", "title": f"Матриця помилок (тест, поріг {thr:.2f})",
             "subtitle": "TP — виявлені хворі, FN — пропущені, FP — хибні тривоги, TN — правильно здорові.",
             "matrix": {"tp": mt["TP"], "fp": mt["FP"], "tn": mt["TN"], "fn": mt["FN"]}},
            {"type": "bar", "title": "Розподіл прогнозованого ризику (тест)",
             "subtitle": "Сині — здорові, червоні — хворі. Що менше перекриття, то краще модель розділяє класи.",
             "labels": [f"{int(a * 100)}–{int(b * 100)}%" for a, b in zip(bins[:-1], bins[1:])],
             "stacked": [{"name": "Здорові (0)", "values": h0.tolist()}, {"name": "Хворі (1)", "values": h1.tolist()}],
             "y_label": "Пацієнтів"},
        ]

    def runs(self):
        path = self.registry / "runs.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()][::-1]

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
        return json.loads(path.read_text(encoding="utf-8")).get("run_id", "default") if path.exists() else "default"

    def set_active(self, run_id):
        with self.lock:
            self.registry.mkdir(parents=True, exist_ok=True)
            (self.registry / "active.json").write_text(
                json.dumps({"run_id": run_id, "activated_at": datetime.now().isoformat(timespec="seconds")}),
                encoding="utf-8")

    def active_mtime(self):
        path = self.registry / "active.json"
        return path.stat().st_mtime if path.exists() else 0.0


def _finite(obj):
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_finite(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj
