"""(S)ARIMA on log prices: AIC grid selection, forecasting, live forward forecast.

The grid includes the random walk, stationarity/invertibility are enforced (falling back per
spec when the enforced fit fails) and non-converged fits are excluded.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .. import config

ORDER_GRID = [(p, 1, q) for p in (0, 1, 2) for q in (0, 1, 2)]
SEAS_GRID = [(0, 0, 0, 0), (1, 0, 0, 12), (0, 0, 1, 12), (1, 0, 1, 12)]
RANDOM_WALK = ((0, 1, 0), (0, 0, 0, 0))
FALLBACK_LIVE_SPEC = ((2, 1, 2), (0, 0, 0, 0))     # live model when no specification converges


@dataclass
class FitResult:
    res: object
    order: tuple
    seasonal: tuple
    aic: float
    converged: bool
    enforced: bool

    @property
    def spec(self) -> tuple:
        return (self.order, self.seasonal)

    @property
    def label(self) -> str:
        o = ",".join(map(str, self.order))
        s = ",".join(map(str, self.seasonal))
        return f"ARIMA({o})" if self.seasonal == (0, 0, 0, 0) else f"SARIMA({o})x({s})"


def spec_label(spec: tuple, prefix: str = "ARIMA") -> str:
    order, seasonal = spec
    o = ",".join(map(str, order))
    if tuple(seasonal) == (0, 0, 0, 0):
        return f"{prefix}({o})"
    return f"S{prefix}({o})x({','.join(map(str, seasonal))})"


def fit_sarimax(y_log: np.ndarray, order, seasonal=(0, 0, 0, 0), exog=None, *, enforce: bool = True,
                maxiter: int = 400, method: str | None = None, fallback_unenforced: bool = True) -> FitResult:
    """Fit one specification. ``converged`` comes from the optimiser's own flag."""
    kw = dict(order=tuple(order), seasonal_order=tuple(seasonal), trend="n",
              enforce_stationarity=enforce, enforce_invertibility=enforce)
    fit_kw = dict(disp=False, maxiter=maxiter)
    if method:
        fit_kw["method"] = method
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = SARIMAX(y_log, exog=exog, **kw).fit(**fit_kw)
            enforced = enforce
        except Exception:
            if not (enforce and fallback_unenforced):
                raise
            kw.update(enforce_stationarity=False, enforce_invertibility=False)
            res = SARIMAX(y_log, exog=exog, **kw).fit(**fit_kw)
            enforced = False
    conv = bool(res.mle_retvals.get("converged", True)) if hasattr(res, "mle_retvals") and res.mle_retvals else True
    return FitResult(res, tuple(order), tuple(seasonal), float(res.aic), conv, enforced)


def fit_arima_aic(train_prices: np.ndarray, *, grid=None, seas_grid=None,
                  require_converged: bool = True, maxiter: int = 400) -> tuple[FitResult | None, pd.DataFrame]:
    """AIC-select over the grid on TRAIN data only. Returns (best fit, table of all fits)."""
    grid = grid if grid is not None else ORDER_GRID
    seas_grid = seas_grid if seas_grid is not None else SEAS_GRID
    y = np.log(np.clip(np.asarray(train_prices, dtype=float), 1e-6, None))
    rows, best = [], None
    for o in grid:
        for s in seas_grid:
            try:
                fr = fit_sarimax(y, o, s, maxiter=maxiter)
            except Exception as e:  # noqa: BLE001
                rows.append({"order": o, "seasonal": s, "aic": np.nan, "converged": False, "error": str(e)[:80]})
                continue
            rows.append({"order": o, "seasonal": s, "aic": fr.aic, "converged": fr.converged, "error": ""})
            eligible = np.isfinite(fr.aic) and (fr.converged or not require_converged)
            if eligible and (best is None or fr.aic < best.aic):
                best = fr
    return best, pd.DataFrame(rows)


def forecast_levels(res, steps: int, *, alpha: float = config.CI_ALPHA, exog=None,
                    point: str = "median") -> pd.DataFrame:
    """Back-transform a log-space forecast. ``point='mean'`` applies exp(mu + var/2)."""
    fc = res.get_forecast(steps=steps, exog=exog)
    mu = np.asarray(fc.predicted_mean, dtype=float)
    conf = fc.conf_int(alpha=alpha)
    conf = conf.values if hasattr(conf, "values") else np.asarray(conf)
    lo, hi = np.exp(conf[:, 0]), np.exp(conf[:, 1])
    if point == "mean":
        var = np.asarray(fc.var_pred_mean, dtype=float)
        pt = np.exp(mu + var / 2.0)
    else:
        pt = np.exp(mu)
    return pd.DataFrame({"point": pt, "lo": lo, "hi": hi, "log_mu": mu})


def live_forecast(prices: pd.Series, *, spec: tuple | None = None, horizon: int = config.LIVE_HORIZON,
                  point: str = "median", spec_source: str = "aic_selected") -> tuple[dict, object]:
    """12-month forward forecast from the last complete month (JSON block + fitted results).

    ``prices`` is month-indexed; ``spec`` is the AIC-selected specification.
    """
    prices = prices.dropna().astype(float)
    last_dt = pd.Timestamp(prices.index.max())
    y = np.log(np.clip(prices.values, 1e-6, None))
    spec = spec or FALLBACK_LIVE_SPEC
    fr = fit_sarimax(y, spec[0], spec[1])
    fl = forecast_levels(fr.res, horizon, point=point)
    series = []
    for i in range(horizon):
        fd = last_dt + pd.DateOffset(months=i + 1)
        series.append({"date": fd.strftime("%Y-%m-%d"), "point": round(float(fl["point"][i]), 4),
                       "ci_lower": round(float(max(0.0, fl["lo"][i])), 4), "ci_upper": round(float(fl["hi"][i]), 4)})
    block = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_obs": int(len(prices)),
        "last_obs": last_dt.strftime("%Y-%m-%d"),
        "model": spec_label(spec),
        "order": list(spec[0]), "seasonal_order": list(spec[1]),
        "spec_source": spec_source,
        "log_space": True, "point_type": point,
        "horizon": horizon, "aic": float(fr.aic), "converged": bool(fr.converged),
        "series": series,
    }
    return block, fr.res
