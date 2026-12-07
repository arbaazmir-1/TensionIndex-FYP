"""Feature importances computed on out-of-window rows only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from .metrics import safe_pr_auc
from .rolling_origin import RollingOriginResult


def _shap_values(model, X):
    import shap
    sv = shap.TreeExplainer(model).shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]
    if isinstance(sv, np.ndarray) and sv.ndim == 3:
        sv = sv[:, :, 1]
    return np.asarray(sv)


def shap_importance_oow(res: RollingOriginResult, frame: pd.DataFrame, feat_cols: list[str]) -> pd.Series:
    """Mean |SHAP| per feature over each window's OWN test rows, pooled across windows."""
    X_all = frame[feat_cols].values
    month = frame["month"]
    acc: dict[str, list] = {}
    for w_idx, art in res.artifacts.items():
        _, te = art.window.masks(month)
        Xte = art.scaler_clip.transform(X_all[te])[:, art.feat_idx]
        try:
            sv = _shap_values(art.model, Xte)
        except Exception:
            continue
        for j, f in enumerate(art.features):
            acc.setdefault(f, []).extend(np.abs(sv[:, j]).tolist())
    return pd.Series({f: float(np.mean(v)) for f, v in acc.items()}).sort_values(ascending=False)


def permutation_importance_oow(res: RollingOriginResult, frame: pd.DataFrame, feat_cols: list[str], *,
                               n_repeats: int = 10, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """PR-AUC drop on the POOLED out-of-window predictions when a feature is shuffled within each
    window's test rows (each window scored by its own model). Features absent from a window's
    top-k are untouched there."""
    rng = np.random.default_rng(seed)
    X_all = frame[feat_cols].values
    month = frame["month"]
    per_window = []
    for w_idx, art in res.artifacts.items():
        _, te = art.window.masks(month)
        Xte = art.scaler_clip.transform(X_all[te])[:, art.feat_idx]
        per_window.append((art, Xte, res.labels[res.window_id == w_idx]))
    base_probs = np.concatenate([art.model.predict_proba(Xte)[:, 1] for art, Xte, _ in per_window])
    labels = np.concatenate([y for _, _, y in per_window])
    base = safe_pr_auc(labels, base_probs)
    union = sorted({f for art, _, _ in per_window for f in art.features})
    rows = []
    for f in union:
        drops = []
        for _ in range(n_repeats):
            probs = []
            for art, Xte, _ in per_window:
                if f in art.features:
                    j = art.features.index(f)
                    Xp = Xte.copy()
                    Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
                    probs.append(art.model.predict_proba(Xp)[:, 1])
                else:
                    probs.append(art.model.predict_proba(Xte)[:, 1])
            drops.append(base - safe_pr_auc(labels, np.concatenate(probs)))
        rows.append({"feature": f, "importance_mean": float(np.mean(drops)), "importance_std": float(np.std(drops)),
                     "n_windows": int(sum(f in art.features for art, _, _ in per_window))})
    out = pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    out.attrs["base_pr_auc"] = base
    out.attrs["n_oow_rows"] = int(len(labels))
    return out
