"""Operating thresholds. The pre-registered rule is ``threshold_base_rate_matched``."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_score

DEFAULT_GRID = np.arange(0.05, 0.95, 0.01)


def threshold_base_rate_matched(py, pp, grid=None) -> float:
    """Pre-registered rule: choose the threshold whose flag rate on the TRAINING out-of-fold
    predictions is closest to the training base rate (flag as often as shocks happen)."""
    grid = DEFAULT_GRID if grid is None else grid
    py, pp = np.asarray(py).astype(int), np.asarray(pp, float)
    if len(py) == 0:
        return 0.5
    target = float(py.mean())
    flag = np.array([(pp >= t).mean() for t in grid])
    return float(grid[int(np.argmin(np.abs(flag - target)))])


def threshold_alert_budget(p_window: np.ndarray, base_rate_train: float, grid=None) -> float:
    """Pre-registered, label-free rule for one rolling window: flag the top ``base_rate_train``
    share of that window's own months (an alert budget equal to the historical shock frequency).
    Uses only the window's score distribution, never its labels; robust to the calibration drift
    between training out-of-fold scores and out-of-window scores."""
    grid = DEFAULT_GRID if grid is None else grid
    p = np.asarray(p_window, float)
    if len(p) == 0:
        return 0.5
    q = float(np.clip(1.0 - base_rate_train, 0.0, 1.0))
    cut = float(np.quantile(p, q))
    # snap to the reporting grid, choosing the grid value that flags closest to the budget
    target = max(1, int(round(base_rate_train * len(p))))
    flags = np.array([(p >= t).sum() for t in grid])
    best = grid[int(np.argmin(np.abs(flags - target) + 1e-6 * np.abs(grid - cut)))]
    return float(best)


def threshold_causal_quantile(history, base_rate_train: float) -> float:
    """Pre-registered, causal and label-free rule: flag a month when its score lies in the top
    ``base_rate_train`` share of the scores produced BEFORE its window (the earlier windows'
    out-of-window scores; the window's own training out-of-fold scores for the first window).
    Unlike ``threshold_alert_budget`` it never looks at the other months of the window being
    scored, so the threshold could have been set in real time."""
    h = np.asarray(history, float)
    h = h[np.isfinite(h)]
    if len(h) == 0:
        return 0.5
    return float(np.quantile(h, float(np.clip(1.0 - base_rate_train, 0.0, 1.0))))


def is_degenerate(y, p, thr) -> bool:
    """True when the operating point is no better than flagging everything: flag rate > 2x base
    rate or precision <= 1.1x base rate (the same guard the OOF rule uses, applied on test rows)."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    if len(y) == 0 or y.sum() == 0:
        return True
    pred = (p >= thr).astype(int)
    base = y.mean()
    prc = precision_score(y, pred, zero_division=0)
    return bool(pred.mean() > min(0.95, 2.0 * base) or prc <= 1.1 * base)
