"""Forecast accuracy metrics, interval scores and the Diebold-Mariano test."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def mape(actual, point) -> float:
    a, f = np.asarray(actual, float), np.asarray(point, float)
    denom = np.where(np.abs(a) < 1e-9, np.nan, np.abs(a))
    return float(np.nanmean(np.abs((a - f) / denom)) * 100)


def rmse(actual, point) -> float:
    a, f = np.asarray(actual, float), np.asarray(point, float)
    return float(np.sqrt(np.mean((a - f) ** 2)))


def mae(actual, point) -> float:
    a, f = np.asarray(actual, float), np.asarray(point, float)
    return float(np.mean(np.abs(a - f)))


def mase(actual, point, insample_naive_mae: float) -> float:
    """Mean absolute error scaled by the in-sample one-step naive MAE (Hyndman & Koehler)."""
    if not np.isfinite(insample_naive_mae) or insample_naive_mae <= 0:
        return float("nan")
    return mae(actual, point) / float(insample_naive_mae)


def coverage(actual, lo, hi) -> float:
    a, l, h = (np.asarray(x, float) for x in (actual, lo, hi))
    ok = ~(np.isnan(l) | np.isnan(h))
    return float(np.mean((a[ok] >= l[ok]) & (a[ok] <= h[ok]))) if ok.any() else float("nan")


def mean_width(lo, hi) -> float:
    l, h = np.asarray(lo, float), np.asarray(hi, float)
    return float(np.nanmean(h - l))


def diebold_mariano(e1, e2, h: int = 1, power: int = 2) -> tuple[float, float]:
    """DM test of equal predictive accuracy (loss = |e|^power), HAC variance with h-1 lags,
    Harvey-Leybourne-Newbold small-sample correction, two-sided p-value from t(n-1).

    Negative statistic means model 1 (first argument) has the LOWER loss.
    """
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    ok = ~(np.isnan(e1) | np.isnan(e2))
    d = np.abs(e1[ok]) ** power - np.abs(e2[ok]) ** power
    n = len(d)
    if n < 8:
        return float("nan"), float("nan")
    dbar = d.mean()
    dc = d - dbar
    lrv = float(np.dot(dc, dc)) / n
    for k in range(1, max(h - 1, 0) + 1):
        if k >= n:
            break
        gamma = float(np.dot(dc[k:], dc[:-k])) / n
        lrv += 2.0 * (1 - k / h) * gamma
    if lrv <= 0:
        return float("nan"), float("nan")
    dm = dbar / np.sqrt(lrv / n)
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = float(dm * corr)
    p = float(2 * (1 - stats.t.cdf(abs(stat), df=n - 1)))
    return stat, p


def score_forecasts(wf: pd.DataFrame, scale_mae: float, *, baseline_model: str = "naive",
                    alpha: float = 0.10) -> pd.DataFrame:
    """Long metric table from a walk-forward frame (columns: model, horizon, origin, actual, point, lo, hi).

    Per (model, horizon): mape, rmse, mae, mase, ci coverage/width (when intervals exist),
    n_forecasts, and DM stat/p vs ``baseline_model`` at the same horizon.
    """
    rows = []
    base = wf[wf.model == baseline_model].set_index(["horizon", "origin"])
    for (model, h), g in wf.groupby(["model", "horizon"]):
        a, f = g["actual"].values, g["point"].values
        rows += [dict(model=model, horizon=int(h), metric="mape", value=mape(a, f)),
                 dict(model=model, horizon=int(h), metric="rmse", value=rmse(a, f)),
                 dict(model=model, horizon=int(h), metric="mae", value=mae(a, f)),
                 dict(model=model, horizon=int(h), metric="mase", value=mase(a, f, scale_mae)),
                 dict(model=model, horizon=int(h), metric="n_forecasts", value=float(len(g)))]
        if g["lo"].notna().any():
            rows += [dict(model=model, horizon=int(h), metric=f"ci{int((1 - alpha) * 100)}_coverage", value=coverage(a, g["lo"].values, g["hi"].values)),
                     dict(model=model, horizon=int(h), metric=f"ci{int((1 - alpha) * 100)}_mean_width", value=mean_width(g["lo"].values, g["hi"].values))]
        if model != baseline_model and len(base):
            gi = g.set_index("origin")
            common = gi.index.intersection(base.loc[h].index) if h in base.index.get_level_values(0) else []
            if len(common) >= 8:
                e_m = gi.loc[common, "actual"].values - gi.loc[common, "point"].values
                e_b = base.loc[h].loc[common, "actual"].values - base.loc[h].loc[common, "point"].values
                stat, p = diebold_mariano(e_m, e_b, h=int(h))
                rows += [dict(model=model, horizon=int(h), metric=f"dm_stat_vs_{baseline_model}", value=stat),
                         dict(model=model, horizon=int(h), metric=f"dm_p_vs_{baseline_model}", value=p)]
    return pd.DataFrame(rows)
