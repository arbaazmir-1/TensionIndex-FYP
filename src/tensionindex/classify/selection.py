"""Feature selection (``rf_topk``) and the pre-registered rule for choosing between candidate models."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .. import config


def rf_topk(X_train, y_train, k: int = 30, seed: int = config.RANDOM_STATE, n_estimators: int = 200) -> np.ndarray:
    """Indices of the top-k features by balanced-RF importance."""
    rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=8, class_weight="balanced",
                                random_state=seed, n_jobs=-1).fit(X_train, y_train)
    return np.argsort(rf.feature_importances_)[::-1][:k]


SELECTION_RULE = "mean_train_oof_pr_auc"


def select_candidate(scores: dict, preferred: str | None = None) -> str:
    """Pick the candidate model with the highest mean TRAINING out-of-fold PR-AUC.

    The score is computed on each window's training rows only, so the choice is made without
    ever looking at an out-of-window label. Non-finite scores lose to any finite one, and ties
    go to ``preferred`` (the commodity's pre-registered boosting model) so the rule is
    deterministic and the default never changes by accident.
    """
    if not scores:
        raise ValueError("select_candidate needs at least one candidate")

    def key(name):
        v = scores[name]
        finite = v is not None and np.isfinite(v)
        return (1 if finite else 0, float(v) if finite else 0.0, 1 if name == preferred else 0)

    return max(scores, key=key)
