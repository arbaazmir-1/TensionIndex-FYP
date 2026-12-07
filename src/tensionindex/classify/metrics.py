"""Classification metrics and bootstrap intervals.

Beyond the threshold metrics this module scores the probabilities themselves: Brier skill
against a constant-climatology forecast, log loss, the slope and intercept of a logistic
recalibration, the quantile-binned expected calibration error, and precision and lift inside an
alert budget of ``round(base_rate * n)`` months. ``paired_block_bootstrap`` compares two score
vectors on the same rows while respecting the serial dependence of monthly data.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)

from .. import config

#: sklearn 1.8 deprecated ``penalty=``; an elastic net is now a float ``l1_ratio`` and an
#: unpenalised fit is ``C=np.inf``.
_PENALTY_DEPRECATED = LogisticRegression().get_params().get("penalty") == "deprecated"


def logistic_kwargs(*, C: float | None = None, l1_ratio: float | None = None) -> dict:
    """Spell the LogisticRegression penalty the way the installed sklearn expects.

    ``l1_ratio=None`` asks for an unpenalised fit, any float for an elastic net.
    """
    if l1_ratio is None:
        return {"C": np.inf} if _PENALTY_DEPRECATED else {"penalty": None}
    kw: dict = {"l1_ratio": float(l1_ratio)}
    if C is not None:
        kw["C"] = float(C)
    if not _PENALTY_DEPRECATED:
        kw["penalty"] = "elasticnet"
    return kw


def safe_roc_auc(y_true, y_prob) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return 0.5
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return 0.5


def safe_pr_auc(y_true, y_prob) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return 0.0
        return float(average_precision_score(y_true, y_prob))
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# probabilistic scoring
# ---------------------------------------------------------------------------
def brier_skill_score(y_true, y_prob, base_rate=None) -> float:
    """1 - Brier / Brier(reference), the reference being a constant-probability forecast.

    ``base_rate`` is that constant: a scalar, or one value per row so each month is scored
    against the base rate of its own training window (the climatology a forecaster knew before
    the month began). ``None`` falls back to the base rate of ``y_true`` itself, the pooled
    evaluation-sample climatology. 0 is no skill over the reference, 1 is perfect, negative is
    worse than always predicting the base rate.
    """
    y = np.asarray(y_true, float)
    p = np.asarray(y_prob, float)
    if len(y) == 0:
        return float("nan")
    ref = np.full(len(y), float(y.mean())) if base_rate is None else np.broadcast_to(np.asarray(base_rate, float), y.shape)
    bs_ref = float(np.mean((ref - y) ** 2))
    if not np.isfinite(bs_ref) or bs_ref <= 0:
        return float("nan")
    return float(1.0 - float(np.mean((p - y) ** 2)) / bs_ref)


def log_loss(y_true, y_prob, eps: float = 1e-15) -> float:
    """Mean negative log likelihood in nats, probabilities clipped to [eps, 1-eps]."""
    y = np.asarray(y_true, float)
    p = np.clip(np.asarray(y_prob, float), eps, 1.0 - eps)
    if len(y) == 0:
        return float("nan")
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log1p(-p)))


def _logit(p, eps: float = 1e-6) -> np.ndarray:
    q = np.clip(np.asarray(p, float), eps, 1.0 - eps)
    return np.log(q / (1.0 - q))


def calibration_slope_intercept(y_true, y_prob, eps: float = 1e-6) -> tuple[float, float]:
    """Slope and intercept of the logistic recalibration ``y ~ sigmoid(b0 + b1 * logit(p))``.

    Slope 1 with intercept 0 is perfect calibration; slope below 1 means the scores are spread
    too widely (over-confident), a negative intercept that they are systematically too high.
    Returns (nan, nan) when the fit is undefined (one class, or constant scores).
    """
    y = np.asarray(y_true).astype(int)
    z = _logit(y_prob, eps)
    if len(y) < 3 or len(np.unique(y)) < 2 or float(np.std(z)) == 0.0:
        return float("nan"), float("nan")
    try:
        fit = LogisticRegression(solver="lbfgs", max_iter=1000, **logistic_kwargs()).fit(z.reshape(-1, 1), y)
        return float(fit.coef_[0][0]), float(fit.intercept_[0])
    except Exception:
        return float("nan"), float("nan")


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """Size-weighted mean |observed frequency - mean score| over ``n_bins`` equal-count bins.

    Quantile bins (not equal-width) so every bin carries the same number of months, which
    matters when the scores pile up near zero. Ties collapse bins rather than emptying them.
    """
    y = np.asarray(y_true, float)
    p = np.asarray(y_prob, float)
    if len(y) == 0:
        return float("nan")
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, int(n_bins) + 1)))
    if len(edges) < 3:
        return float(abs(y.mean() - p.mean()))
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, len(edges) - 2)
    total = 0.0
    for b in np.unique(idx):
        m = idx == b
        total += float(m.sum()) / len(y) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(total)


def alert_budget_k(n: int, base_rate: float) -> int:
    """``round(base_rate * n)`` months, clipped to at least one and at most n."""
    if n <= 0:
        return 0
    return int(np.clip(int(round(float(base_rate) * n)), 1, n))


def precision_at_k(y_true, y_prob, k: int | None = None, base_rate: float | None = None) -> float:
    """Share of real shocks among the k highest-scored months (the alert-budget framing).

    ``k`` defaults to ``round(base_rate * n)``: an operator who can act on as many months per
    year as shocks historically happen. ``base_rate`` should be the TRAINING base rate; it
    falls back to the prevalence of ``y_true``.
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob, float)
    if len(y) == 0:
        return float("nan")
    br = float(y.mean()) if base_rate is None else float(base_rate)
    k = alert_budget_k(len(y), br) if k is None else int(np.clip(k, 1, len(y)))
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].mean())


def lift_at_k(y_true, y_prob, k: int | None = None, base_rate: float | None = None) -> float:
    """precision@k divided by the prevalence in the scored rows: 1.0 is no better than random."""
    y = np.asarray(y_true).astype(int)
    if len(y) == 0 or y.mean() == 0:
        return float("nan")
    return float(precision_at_k(y, y_prob, k=k, base_rate=base_rate) / float(y.mean()))


def classification_summary(y, p, thr: float, *, base_rate_ref=None) -> dict:
    """Threshold metrics plus the probabilistic scores.

    ``base_rate_ref`` is the reference climatology for the Brier skill score and the alert
    budget: a scalar or one value per row (the per-window training base rate). Left out, the
    evaluation sample's own base rate is used and ``brier_skill_reference`` says so.
    """
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    pred = (p >= thr).astype(int)
    slope, intercept = calibration_slope_intercept(y, p)
    k_base = float(np.mean(np.asarray(base_rate_ref, float))) if base_rate_ref is not None else (
        float(y.mean()) if len(y) else float("nan"))
    return {
        "test_f1": float(f1_score(y, pred, zero_division=0)),
        "test_prec": float(precision_score(y, pred, zero_division=0)),
        "test_rec": float(recall_score(y, pred, zero_division=0)),
        "test_acc": float(accuracy_score(y, pred)),
        "test_roc": safe_roc_auc(y, p),
        "test_pr": safe_pr_auc(y, p),
        "test_brier": float(brier_score_loss(y, p)) if len(y) else float("nan"),
        "test_brier_skill": brier_skill_score(y, p, base_rate_ref),
        "test_log_loss": log_loss(y, p),
        "test_cal_slope": slope,
        "test_cal_intercept": intercept,
        "test_ece": expected_calibration_error(y, p),
        "test_precision_at_k": precision_at_k(y, p, base_rate=k_base),
        "test_lift_at_k": lift_at_k(y, p, base_rate=k_base),
        "k_alert_budget": alert_budget_k(len(y), k_base) if len(y) else 0,
        "brier_skill_reference": "training_base_rate" if base_rate_ref is not None else "evaluation_base_rate",
        "base_rate": float(y.mean()) if len(y) else float("nan"),
        "flag_rate": float(pred.mean()) if len(y) else float("nan"),
        "n": int(len(y)), "n_pos": int(y.sum()), "threshold": float(thr),
    }


def _block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Moving-block bootstrap indices (circular) of length n."""
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, n_blocks)
    idx = np.concatenate([(s + np.arange(block)) % n for s in starts])[:n]
    return idx


def bootstrap_test_ci(y_true, y_prob, thr, n_boot: int = 2000, alpha: float = 0.05,
                      seed: int = config.RANDOM_STATE, block: int | None = None) -> dict:
    """Percentile bootstrap CIs. ``block=None`` resamples single months; ``block=6``
    resamples 6-month blocks, which respects the serial dependence of monthly data."""
    rng = np.random.default_rng(seed)
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    n = len(y_true)
    thr = np.broadcast_to(np.asarray(thr, float), (n,))      # a scalar or one threshold per row
    acc = {k: [] for k in ("f1", "precision", "recall", "roc_auc", "pr_auc")}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n) if not block else _block_indices(n, block, rng)
        yt, yp = y_true[idx], y_prob[idx]
        pred = (yp >= thr[idx]).astype(int)
        acc["f1"].append(f1_score(yt, pred, zero_division=0))
        acc["precision"].append(precision_score(yt, pred, zero_division=0))
        acc["recall"].append(recall_score(yt, pred, zero_division=0))
        if 0 < yt.sum() < n:
            acc["roc_auc"].append(safe_roc_auc(yt, yp))
            acc["pr_auc"].append(safe_pr_auc(yt, yp))
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: (float(np.percentile(v, lo)), float(np.percentile(v, hi))) for k, v in acc.items() if v}


def paired_block_bootstrap(y, p_a, p_b, metric_fn: Callable, block: int = 6, n_boot: int = 1000,
                           seed: int = config.RANDOM_STATE) -> dict:
    """95% moving-block bootstrap interval for ``metric(y, p_a) - metric(y, p_b)``.

    The two score vectors are resampled on the SAME row indices, so the comparison is paired and
    the shared difficulty of a month cancels; 6-month blocks keep the serial dependence of
    monthly data. Resamples whose metric is undefined (a block draw with one class) are skipped.
    Returns the observed difference, its interval and the share of resamples above zero.
    """
    y = np.asarray(y).astype(int)
    a, b = np.asarray(p_a, float), np.asarray(p_b, float)
    if not (len(y) == len(a) == len(b)):
        raise ValueError("paired_block_bootstrap needs one label and two scores per row")
    rng = np.random.default_rng(seed)
    n = len(y)
    point = float(metric_fn(y, a) - metric_fn(y, b))
    vals = []
    for _ in range(int(n_boot)):
        idx = _block_indices(n, block, rng) if block else rng.integers(0, n, n)
        yt = y[idx]
        if len(np.unique(yt)) < 2:
            continue
        d = metric_fn(yt, a[idx]) - metric_fn(yt, b[idx])
        if np.isfinite(d):
            vals.append(float(d))
    if not vals:
        return {"value": point, "ci95": [float("nan"), float("nan")], "n_boot": 0, "block": int(block),
                "share_positive": float("nan")}
    return {"value": point, "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            "n_boot": len(vals), "block": int(block), "share_positive": float(np.mean(np.array(vals) > 0))}


def threshold_table(y, p, grid=None) -> pd.DataFrame:
    grid = np.arange(0.05, 0.95, 0.01) if grid is None else grid
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    rows = []
    for t in grid:
        pred = (p >= t).astype(int)
        rows.append({"threshold": float(t), "f1": f1_score(y, pred, zero_division=0),
                     "precision": precision_score(y, pred, zero_division=0),
                     "recall": recall_score(y, pred, zero_division=0), "flag_rate": float(pred.mean())})
    return pd.DataFrame(rows)
