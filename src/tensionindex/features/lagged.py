"""Generic lag / rolling / z-score blocks."""
from __future__ import annotations

import pandas as pd


def _lag_roll_z(s: pd.Series, prefix: str, lags=(1, 2, 3), roll=3, zwin=12,
                spike_win=24, spike_q=0.90, add_spike=True) -> pd.DataFrame:
    """Standard lagged block for an exogenous level series ``s`` indexed by month
    (sorted). lag_k = s.shift(k); rolling/z/spike all built off shift(1) first."""
    s = s.sort_index()
    sh = s.shift(1)
    out = {}
    for L in lags:
        out[f"{prefix}_lag{L}"] = s.shift(L)
    out[f"{prefix}_roll{roll}m"] = sh.rolling(roll, min_periods=1).mean()
    rm = sh.rolling(zwin, min_periods=3).mean()
    rs = sh.rolling(zwin, min_periods=3).std().replace(0, 1e-8)
    out[f"{prefix}_zscore"] = (sh - rm) / rs
    if add_spike:
        thr = sh.rolling(spike_win, min_periods=6).quantile(spike_q)
        out[f"{prefix}_spike"] = (sh > thr).astype(float)
    return pd.DataFrame(out, index=s.index)


def expanding_month_climatology(s: pd.Series) -> pd.Series:
    """Calendar-month mean over months <= t (same calendar month only), aligned with ``s``.

    The anomaly at t uses only data up to t, so its lagged features never see a later month.
    """
    s = s.sort_index()
    return s.groupby(s.index.month).transform(lambda x: x.expanding().mean())
