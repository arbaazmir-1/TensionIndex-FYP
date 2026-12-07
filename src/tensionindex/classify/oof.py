"""Pooled walk-forward (out-of-fold) probabilities."""
from __future__ import annotations

import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit

from .. import config
from .models import INTERNALLY_BALANCED
from .selection import rf_topk

OOF_SPLITS = 10


def pooled_oof_probs(model_proto, X, y, n_splits: int = 5, smote_applied: bool = False, select_k: int | None = None):
    """TimeSeriesSplit OOF probabilities over the training window; per-fold SMOTE only for
    non-internally-balanced models with >= 6 fold positives; retries with 3 folds when the
    pool is too sparse (< 8 positives).

    ``select_k`` re-runs the rf_topk feature screen inside every fold on that fold's training rows
    (X holds all candidate columns). Screening once on the whole window and then cross-validating
    the survivors lets the held-out folds pick the features, which inflates the out-of-fold score
    used to choose models and to fit the Platt map."""
    internally_balanced = type(model_proto).__name__ in INTERNALLY_BALANCED
    cv = TimeSeriesSplit(n_splits=n_splits)
    oy, op = [], []
    for tr_idx, va_idx in cv.split(X):
        if len(np.unique(y[tr_idx])) < 2:
            continue
        Xf, yf = X[tr_idx], y[tr_idx]
        cols = (rf_topk(Xf, yf, k=select_k) if select_k is not None and X.shape[1] > select_k
                else np.arange(X.shape[1]))
        Xf = Xf[:, cols]
        if smote_applied and not internally_balanced and int(np.sum(yf)) >= 6:
            Xf, yf = SMOTE(random_state=config.RANDOM_STATE, k_neighbors=min(5, int(np.sum(yf)) - 1)).fit_resample(Xf, yf)
        try:
            mdl = clone(model_proto)
        except Exception:
            mdl = model_proto
        try:
            mdl.fit(Xf, yf)
            op.append(mdl.predict_proba(X[va_idx][:, cols])[:, 1]); oy.append(y[va_idx])
        except Exception:
            continue
    if not oy:
        if n_splits > 3:
            return pooled_oof_probs(model_proto, X, y, n_splits=3, smote_applied=smote_applied, select_k=select_k)
        return np.array([]), np.array([])
    py, pp = np.concatenate(oy), np.concatenate(op)
    if n_splits > 3 and int(py.sum()) < 8:
        return pooled_oof_probs(model_proto, X, y, n_splits=3, smote_applied=smote_applied, select_k=select_k)
    return py, pp


