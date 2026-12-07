"""Single-origin multi-step holdout, scored next to the baselines to show how one origin
can make every model look bad.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from .arima import fit_arima_aic, fit_sarimax, forecast_levels
from .baselines import BASELINES, insample_naive_mae
from .evaluation import coverage, mae, mape, mase, mean_width, rmse

HOLDOUT_FIXED = "fixed_2022_23_static"
HOLDOUT_LAST12 = "last12_static"


def holdout_masks(month: pd.Index, mode: str) -> tuple[np.ndarray, np.ndarray]:
    m = pd.DatetimeIndex(month)
    if mode == HOLDOUT_FIXED:
        tr = np.asarray(m <= config.ARIMA_TRAIN_END)
        te = np.asarray((m >= config.ARIMA_TEST_START) & (m <= config.ARIMA_TEST_END))
    elif mode == HOLDOUT_LAST12:
        tr = np.zeros(len(m), bool); tr[: len(m) - 12] = True
        te = ~tr
    else:
        raise ValueError(mode)
    return tr, te


def static_holdout(prices: pd.Series, mode: str, *, alpha: float = config.CI_ALPHA,
                   exog: pd.DataFrame | None = None, exog_names: tuple = (), spec: tuple | None = None,
                   fast: bool = False) -> tuple[list[dict], dict]:
    """Rows (long format) for ARIMA (+ baselines) on one static holdout.

    Returns (rows, info) where info carries the selected spec and the forecast path.
    """
    prices = prices.dropna().astype(float)
    tr, te = holdout_masks(prices.index, mode)
    trp, tep = prices.values[tr], prices.values[te]
    tr_dates, te_dates = prices.index[tr], prices.index[te]
    n_test = len(tep)
    scale = insample_naive_mae(trp)
    common = dict(holdout=mode, horizon=np.nan, n_train=int(len(trp)), train_end=tr_dates[-1].strftime("%Y-%m-%d"),
                  test_start=te_dates[0].strftime("%Y-%m-%d"), test_end=te_dates[-1].strftime("%Y-%m-%d"))

    rows: list[dict] = []
    info: dict = {}

    def _emit(model, family, point, lo=None, hi=None, **extra):
        a = tep
        base = dict(common, model=model, model_family=family, **extra)
        rows.extend([dict(base, metric="mape", value=mape(a, point)), dict(base, metric="rmse", value=rmse(a, point)),
                     dict(base, metric="mae", value=mae(a, point)), dict(base, metric="mase", value=mase(a, point, scale)),
                     dict(base, metric="n_forecasts", value=float(n_test))])
        if lo is not None:
            rows.extend([dict(base, metric=f"ci{int((1 - alpha) * 100)}_coverage", value=coverage(a, lo, hi)),
                         dict(base, metric=f"ci{int((1 - alpha) * 100)}_mean_width", value=mean_width(lo, hi))])

    # baselines
    for name, fn in BASELINES.items():
        _emit(name, "baseline", fn(trp, n_test), converged=True, log_space=False, point_type="point",
              conditional_exog=False)

    # ARIMA (AIC-selected on train)
    y_log = np.log(np.clip(trp, 1e-6, None))
    if spec is None:
        best, table = fit_arima_aic(trp, seas_grid=None if not fast else [(0, 0, 0, 0)])
        info["selection_table"] = table
    else:
        best = fit_sarimax(y_log, spec[0], spec[1])
    if best is not None:
        fl = forecast_levels(best.res, n_test, alpha=alpha)
        fc = fl["point"].values
        label = best.label
        _emit(label, "arima", fc, fl["lo"].values, fl["hi"].values, converged=bool(best.converged),
              log_space=True, point_type="median", conditional_exog=False, aic=float(best.aic))
        rows.append(dict(common, model=label, model_family="arima", metric="aic", value=float(best.aic),
                         converged=bool(best.converged), log_space=True, point_type="median",
                         conditional_exog=False))
        info["spec"] = best.spec
        info["aic"] = float(best.aic)
        info["converged"] = bool(best.converged)

    # ARIMAX: conditional on realised exogenous values over the holdout
    if exog is not None and best is not None:
        from .arimax import fit_arimax_conditional
        ax = fit_arimax_conditional(prices, exog, best.spec, tr, te)
        if ax is not None:
            label = best.label.replace("ARIMA", "ARIMAX") + "+" + ",".join(exog_names)
            _emit(label, "arimax", ax["point"], ax["lo"], ax["hi"], converged=bool(ax["converged"]), log_space=True,
                  point_type="median", conditional_exog=True, aic=float(ax["aic"]), exog_vars=",".join(exog_names))
            info["arimax_converged"] = bool(ax["converged"])
    info["forecast_path"] = None if best is None else pd.DataFrame(
        {"month": te_dates, "actual": tep, "point": fc, "lo": fl["lo"].values, "hi": fl["hi"].values})
    info["train_path"] = pd.DataFrame({"month": tr_dates, "price": trp})
    return rows, info
