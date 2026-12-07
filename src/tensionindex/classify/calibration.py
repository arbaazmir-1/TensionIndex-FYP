"""Per-window Platt calibration for the rolling-origin models."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

# The boosted and elastic-net models rank shock months usefully but their scores are not
# probabilities: a class-weighted logistic fit or a deep boosted ensemble spreads scores toward
# 0 and 1, and the Brier skill of every candidate came out negative. A Platt map (sigmoid of the
# affine-transformed logit) fitted on the window's TRAINING out-of-fold predictions repairs the
# scale without touching the ranking, so ROC / PR-AUC / F1 and the flags are unchanged while the
# Brier score, log loss and ECE describe honest probabilities. Windows with too few training
# positives keep the raw scores (identity map) and say so.

MIN_CAL_POSITIVES = 5
_EPS = 1e-12


def _logit(p):
    p = np.clip(np.asarray(p, float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


@dataclass(frozen=True)
class PlattCalibrator:
    """``p -> sigmoid(a * logit(p) + b)``; identity when ``fitted`` is False."""
    a: float = 1.0
    b: float = 0.0
    fitted: bool = False
    n: int = 0
    n_pos: int = 0
    METHOD = "platt_train_oof"

    def apply(self, p):
        if not self.fitted:
            return np.asarray(p, float)
        return 1.0 / (1.0 + np.exp(-(self.a * _logit(p) + self.b)))

    def to_dict(self) -> dict:
        return {"method": self.METHOD, "a": float(self.a), "b": float(self.b), "fitted": bool(self.fitted),
                "n": int(self.n), "n_pos": int(self.n_pos)}

    @classmethod
    def from_dict(cls, d: dict | None) -> "PlattCalibrator | None":
        if not d:
            return None
        return cls(float(d.get("a", 1.0)), float(d.get("b", 0.0)), bool(d.get("fitted", False)),
                   int(d.get("n", 0)), int(d.get("n_pos", 0)))


def fit_platt(p_oof, y_oof, min_pos: int = MIN_CAL_POSITIVES) -> PlattCalibrator:
    """Fit the Platt map on out-of-fold predictions with Platt's smoothed targets.

    The targets ``(n_pos + 1) / (n_pos + 2)`` and ``1 / (n_neg + 2)`` keep the fit finite when
    the OOF scores separate the classes. Fewer than ``min_pos`` positives or negatives, a failed
    optimisation or a non-positive slope (which would reverse the ranking) return the identity.
    """
    y = np.asarray(y_oof).astype(int)
    p = np.asarray(p_oof, float)
    n, n_pos = int(len(y)), int(y.sum())
    if n_pos < min_pos or (n - n_pos) < min_pos:
        return PlattCalibrator(n=n, n_pos=n_pos)
    z = _logit(p)
    t = np.where(y == 1, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / ((n - n_pos) + 2.0))

    def objective(w):
        s = w[0] * z + w[1]
        sig = 1.0 / (1.0 + np.exp(-s))
        loss = float(np.sum(t * np.logaddexp(0.0, -s) + (1.0 - t) * np.logaddexp(0.0, s)))
        grad = np.array([np.sum((sig - t) * z), np.sum(sig - t)])
        return loss, grad

    try:
        res = minimize(objective, x0=np.array([1.0, 0.0]), jac=True, method="L-BFGS-B")
    except Exception:  # noqa: BLE001
        return PlattCalibrator(n=n, n_pos=n_pos)
    a, b = float(res.x[0]), float(res.x[1])
    if not res.success or not np.isfinite([a, b]).all() or a <= 0:
        return PlattCalibrator(n=n, n_pos=n_pos)
    return PlattCalibrator(a, b, True, n, n_pos)
