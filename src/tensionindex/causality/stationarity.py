"""Stationarity diagnostics and the transforms used before Granger testing."""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


def adf_pvalue(s: pd.Series, autolag: str = "AIC") -> float:
    x = pd.Series(s).dropna().values.astype(float)
    if len(x) < 20 or np.allclose(x, x[0]):
        return float("nan")
    try:
        return float(adfuller(x, autolag=autolag)[1])
    except Exception:
        return float("nan")


def make_stationary(s: pd.Series, method: str) -> pd.Series:
    """level | diff | dlog | demean_rolling24 (subtract the trailing 24-month mean, excluding t)."""
    s = pd.Series(s).astype(float)
    if method == "level":
        return s
    if method == "diff":
        return s.diff()
    if method == "dlog":
        return np.log(s.clip(lower=1e-9)).diff()
    if method == "demean_rolling24":
        return s - s.shift(1).rolling(24, min_periods=12).mean()
    raise ValueError(method)


def volatility_proxy(log_ret: pd.Series, method: str = "abs_demeaned24") -> pd.Series:
    """Realised-volatility proxy from log returns. ``abs`` is |r_t|; the default removes its
    slow-moving level so a trend cannot masquerade as causality."""
    a = pd.Series(log_ret).abs()
    if method == "abs":
        return a
    if method == "abs_demeaned24":
        return make_stationary(a, "demean_rolling24")
    raise ValueError(method)
