"""ARIMAX with train-only scaling/imputation of lagged exogenous regressors."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .arima import fit_sarimax, forecast_levels


def prepare_exog(exog: pd.DataFrame, month_index: pd.Index, train_mask: np.ndarray) -> tuple[np.ndarray, StandardScaler]:
    """Align to the price index, impute NaNs with TRAIN means, standardise on TRAIN rows."""
    raw = exog.reindex(pd.DatetimeIndex(month_index)).astype(float).values
    train_mean = np.nanmean(raw[train_mask], axis=0)
    train_mean = np.where(np.isnan(train_mean), 0.0, train_mean)
    filled = np.where(np.isnan(raw), train_mean, raw)
    scaler = StandardScaler().fit(filled[train_mask])
    return scaler.transform(filled), scaler


def fit_arimax_conditional(prices: pd.Series, exog: pd.DataFrame, spec: tuple, train_mask: np.ndarray,
                           test_mask: np.ndarray, *, alpha: float = 0.10) -> dict | None:
    """Fit on train rows, forecast the test rows conditional on their realised regressors."""
    vals = prices.values.astype(float)
    Xs, _ = prepare_exog(exog, prices.index, train_mask)
    y_log = np.log(np.clip(vals[train_mask], 1e-6, None))
    fr = None
    for method in ("lbfgs", "nm", "powell"):
        try:
            fr = fit_sarimax(y_log, spec[0], spec[1], exog=Xs[train_mask], maxiter=800, method=method)
            break
        except Exception:
            continue
    if fr is None:
        return None
    fl = forecast_levels(fr.res, int(test_mask.sum()), alpha=alpha, exog=Xs[test_mask])
    return {"point": fl["point"].values, "lo": fl["lo"].values, "hi": fl["hi"].values,
            "aic": float(fr.aic), "converged": bool(fr.converged), "res": fr.res}


def exog_frame_for(spec_exog: tuple, base_clean: pd.DataFrame) -> pd.DataFrame:
    """Month-indexed lag-1 regressors from the Brent base frame (disaster severity lagged here)."""
    src = base_clean[["month", "disaster_severity_score", "gpr_lag1", "gepu_lag1", "gprt_lag1"]].copy()
    src["disaster_severity_lag1"] = src["disaster_severity_score"].shift(1)
    return src.set_index("month")[list(spec_exog)]
