"""Expanding-origin walk-forward forecasting at several horizons."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from .arima import fit_arima_aic, fit_sarimax, forecast_levels
from .baselines import BASELINES

WF_COLUMNS = ["model", "origin", "horizon", "target_month", "actual", "point", "lo", "hi", "conditional_exog"]


def _origins(prices: pd.Series, origin_start: pd.Timestamp) -> list[int]:
    idx = prices.index
    first = int(np.searchsorted(idx.values, np.datetime64(pd.Timestamp(origin_start))))
    first = max(first, 24)                       # need some history to fit anything
    return list(range(first, len(idx) - 1))      # origin i forecasts i+1 .. i+H


def walk_forward_baselines(prices: pd.Series, *, horizons=config.HORIZONS,
                           origin_start=config.WALKFORWARD_ORIGIN_START) -> pd.DataFrame:
    vals, idx = prices.values.astype(float), prices.index
    rows = []
    for i in _origins(prices, origin_start):
        train = vals[: i + 1]
        H = max(horizons)
        for name, fn in BASELINES.items():
            fc = fn(train, H)
            for h in horizons:
                j = i + h
                if j < len(vals):
                    rows.append((name, idx[i], h, idx[j], vals[j], float(fc[h - 1]), np.nan, np.nan, False))
    return pd.DataFrame(rows, columns=WF_COLUMNS)


def walk_forward_arima(prices: pd.Series, *, spec: tuple | None = None, model_name: str = "arima",
                       horizons=config.HORIZONS, origin_start=config.WALKFORWARD_ORIGIN_START,
                       refit_every: int = 12, alpha: float = config.CI_ALPHA,
                       reselect_at_refit: bool = False, exog: pd.DataFrame | None = None,
                       point: str = "median", fast: bool = False) -> tuple[pd.DataFrame, dict]:
    """Rolling one-origin-at-a-time forecasts for an ARIMA spec on log prices.

    The model is re-estimated every ``refit_every`` origins; between refits the state is
    updated with ``append(refit=False)``. ``spec=None`` AIC-selects on the first origin's
    training sample (and again at every refit when ``reselect_at_refit``).
    ``exog`` (month-indexed, already lagged) makes it ARIMAX: horizon-1 forecasts use only
    information available at the origin (the lag-1 regressor for month t+1 is x_t); longer
    horizons use realised regressors and are flagged ``conditional_exog=True``.
    """
    vals, idx = prices.values.astype(float), prices.index
    y = np.log(np.clip(vals, 1e-6, None))
    X = None
    if exog is not None:
        X = exog.reindex(idx).astype(float)
        X = X.fillna(X.loc[: idx[0]].mean() if len(X) else 0).ffill().bfill().values  # regressors, already lagged
    origins = _origins(prices, origin_start)
    rows, meta = [], {"spec": None, "refits": 0, "selection_table": None, "n_nonconverged": 0}
    res, since_refit = None, 0
    H = max(horizons)
    for k, i in enumerate(origins):
        need_fit = res is None or since_refit >= refit_every
        if need_fit:
            if spec is None or (reselect_at_refit and res is not None):
                seas = None if not fast else [(0, 0, 0, 0)]
                best, table = fit_arima_aic(vals[: i + 1], seas_grid=seas)
                if best is None:
                    raise RuntimeError("no ARIMA spec converged in walk-forward selection")
                spec_used = best.spec
                if meta["spec"] is None:
                    meta["spec"], meta["selection_table"] = spec_used, table
            else:
                spec_used = spec if spec is not None else meta["spec"]
                meta["spec"] = spec_used
            fr = fit_sarimax(y[: i + 1], spec_used[0], spec_used[1],
                             exog=None if X is None else X[: i + 1])
            res = fr.res
            meta["refits"] += 1
            meta["n_nonconverged"] += int(not fr.converged)
            since_refit = 0
        else:
            res = res.append(y[i: i + 1], exog=None if X is None else X[i: i + 1], refit=False)
        since_refit += 1
        steps = min(H, len(vals) - 1 - i)
        fx = None if X is None else X[i + 1: i + 1 + steps]
        fl = forecast_levels(res, steps, alpha=alpha, exog=fx, point=point)
        for h in horizons:
            j = i + h
            if j < len(vals):
                rows.append((model_name, idx[i], h, idx[j], vals[j], float(fl["point"][h - 1]),
                             float(fl["lo"][h - 1]), float(fl["hi"][h - 1]), bool(X is not None and h > 1)))
    return pd.DataFrame(rows, columns=WF_COLUMNS), meta


def walk_forward_month_end(prices: pd.Series, gap: pd.Series, *, horizons=config.HORIZONS,
                           origin_start=config.WALKFORWARD_ORIGIN_START, alpha: float = config.CI_ALPHA,
                           window: int = 36, min_errors: int = 12) -> pd.DataFrame:
    """No-change forecast from the latest daily close instead of the latest monthly average.

    At origin month m the monthly average is known and so is the last close of m: point =
    average(m) * (1 + gap), where ``gap`` (``features.price.month_end_block``'s ``me_gap_last``) is
    the close-to-average gap of month m, stored on row m+1. Without a gap it falls back to the
    plain no-change forecast. Intervals are the alpha/2 and 1-alpha/2 quantiles of the model's own
    log errors at the same horizon over the last ``window`` forecasts already realised at the origin
    (causal, so they widen after volatile spells); none until ``min_errors`` exist.
    """
    vals, idx = prices.values.astype(float), prices.index
    g = pd.Series(gap).reindex(idx.shift(1, freq="MS")).values      # gap of month idx[i] lives on row idx[i] + 1
    errors: dict[int, list[tuple[pd.Timestamp, float]]] = {h: [] for h in horizons}
    rows = []
    for i in _origins(prices, origin_start):
        point = vals[i] * (1.0 + g[i]) if np.isfinite(g[i]) else vals[i]
        for h in horizons:
            j = i + h
            if j >= len(vals):
                continue
            past = [e for t, e in errors[h] if t <= idx[i]][-window:]
            lo = hi = np.nan
            if len(past) >= min_errors:
                lo, hi = (point * float(np.exp(np.quantile(past, q))) for q in (alpha / 2, 1 - alpha / 2))
            rows.append(("month_end", idx[i], h, idx[j], vals[j], float(point), lo, hi, False))
            errors[h].append((idx[j], float(np.log(vals[j] / point))))
    return pd.DataFrame(rows, columns=WF_COLUMNS)


def month_end_live(prices: pd.Series, gap: pd.Series, *, steps: int = config.LIVE_HORIZON, alpha: float = config.CI_ALPHA,
                   window: int = 36, min_errors: int = 12) -> list[dict]:
    """Live month-end forecast from the last observed month, with the same causal error quantiles
    as ``walk_forward_month_end`` computed for every horizon 1..steps on the realised history."""
    vals, idx = prices.values.astype(float), prices.index
    g = pd.Series(gap).reindex(idx.shift(1, freq="MS")).values
    pts = np.where(np.isfinite(g), vals * (1.0 + np.nan_to_num(g)), vals)
    out = []
    for h in range(1, steps + 1):
        errs = np.log(vals[h:] / pts[: len(vals) - h])[-window:]
        lo = hi = None
        if len(errs) >= min_errors:
            lo, hi = (float(pts[-1] * np.exp(np.quantile(errs, q))) for q in (alpha / 2, 1 - alpha / 2))
        out.append({"date": (idx[-1] + pd.DateOffset(months=h)).strftime("%Y-%m-01"), "point": float(pts[-1]),
                    "ci_lower": lo, "ci_upper": hi})
    return out
