"""Пояснення прогнозів через SHAP — спільне для ноутбука і Flask API.

Використовується TreeExplainer у режимі model_output="probability": внески ознак
виражені в частках імовірності хвороби, тож їх можна показати пацієнту як
«+12 відсоткових пунктів через тип болю в грудях». Сума всіх внесків = прогноз − базовий ризик.
"""
import numpy as np
import pandas as pd
import shap

from features import FEATURE_COLUMNS, FEATURE_GROUPS


def _inner(model):
    """Дістає сам класифікатор, якщо модель загорнута у Pipeline."""
    return model.steps[-1][1] if hasattr(model, "steps") else model


def make_explainer(model, background: pd.DataFrame):
    return shap.TreeExplainer(_inner(model), data=background,
                              model_output="probability", feature_perturbation="interventional")


def shap_values(explainer, X: pd.DataFrame):
    """-> (масив внесків n × ознаки для класу «хворий», базовий ризик)."""
    vals = explainer.shap_values(X[FEATURE_COLUMNS])
    base = explainer.expected_value
    if isinstance(vals, list):            # старі версії shap: список по класах
        vals = vals[1]
    vals = np.asarray(vals)
    if vals.ndim == 3:                    # (n, ознаки, класи)
        vals = vals[:, :, 1]
    base = np.atleast_1d(base)
    base = float(base[1] if base.size > 1 else base[0])
    return vals, base


def group_contributions(row_values) -> dict:
    """Сумує внески модельних ознак у вхідні показники (one-hot, категорії -> вихідне поле)."""
    out = {}
    for name, v in zip(FEATURE_COLUMNS, row_values):
        g = FEATURE_GROUPS[name]
        out[g] = out.get(g, 0.0) + float(v)
    return out
