"""Own-price feature blocks."""
from __future__ import annotations

import numpy as np
import pandas as pd


def brent_price_block(price: pd.Series) -> pd.DataFrame:
    """Brent price block: monthly_return, rolling_volatility_3m/6m, momentum_1m/3m/6m."""
    out = pd.DataFrame({"price": price.values}, index=price.index)
    ret = out["price"].pct_change(fill_method=None)
    out["monthly_return"] = ret
    out["rolling_volatility_3m"] = ret.shift(1).rolling(3, min_periods=2).std()
    out["rolling_volatility_6m"] = ret.shift(1).rolling(6, min_periods=3).std()
    out["momentum_1m"] = ret.shift(1)
    out["momentum_3m"] = ret.shift(1).rolling(3, min_periods=1).mean()
    out["momentum_6m"] = ret.shift(1).rolling(6, min_periods=1).mean()
    return out


def commodity_price_block(price: pd.Series, *, seasonal: bool, month: pd.Series | None = None) -> pd.DataFrame:
    """Wheat and gas price block (rolling_vol_3m, return_lag*, price_lag*, price_roll*, vol_roll*, ...).

    ``seasonal`` adds return_lag12/9, yoy_return, calendar_month, harvest/planting flags (wheat).
    ``month`` is the month-start Timestamp series aligned with ``price`` (needed when seasonal).
    """
    pm = pd.DataFrame({"price": pd.to_numeric(price, errors="coerce").values}, index=price.index)
    r = pm["price"].pct_change(fill_method=None)
    pm["monthly_return"] = r
    pm["rolling_vol_3m"] = r.shift(1).rolling(3, min_periods=2).std()
    pm["rolling_vol_6m"] = r.shift(1).rolling(6, min_periods=3).std()
    pm["momentum_1m"] = r.shift(1)
    pm["momentum_3m"] = r.rolling(3, min_periods=1).mean().shift(1)
    pm["momentum_6m"] = r.rolling(6, min_periods=1).mean().shift(1)
    for lag in (1, 2, 3, 6):
        pm[f"return_lag{lag}"] = r.shift(lag)
        pm[f"price_lag{lag}"] = pm["price"].shift(lag)
    for w in (3, 6, 12):
        pm[f"price_roll{w}m"] = pm["price"].shift(1).rolling(w, min_periods=1).mean()
        pm[f"vol_roll{w}m"] = pm["rolling_vol_3m"].shift(1).rolling(w, min_periods=1).mean()
    rm = pm["price"].shift(1).rolling(12, min_periods=6).mean()
    rs = pm["price"].shift(1).rolling(12, min_periods=6).std().replace(0, 1e-8)
    pm["price_zscore"] = (pm["price"].shift(1) - rm) / rs
    if seasonal:
        if month is None:
            raise ValueError("seasonal=True needs the month series")
        pm["return_lag12"] = r.shift(12)
        pm["return_lag9"] = r.shift(9)
        pm["yoy_return"] = (pm["price"] / pm["price"].shift(12) - 1).shift(1)
        mo = pd.Series(pd.DatetimeIndex(month).month, index=pm.index)
        pm["calendar_month"] = mo.astype(int)
        pm["is_harvest_q"] = mo.isin([8, 9, 10]).astype(float)
        pm["is_planting_q"] = mo.isin([3, 4, 5]).astype(float)
    v1 = pm["rolling_vol_3m"].shift(1)
    pm["vol_regime"] = (v1 > v1.rolling(12, min_periods=6).median()).astype(float)
    return pm


def month_end_block(daily: pd.Series, min_days: int = 15) -> pd.DataFrame:
    """Month-end features from daily closes, on row t from month t-1's closes only.

    me_gap_last: last close / month mean - 1; me_gap_last5: mean of the last five closes / month
    mean - 1; me_intramonth_vol: std of the daily log returns inside the month. A month with fewer
    than ``min_days`` closes (a partial or missing month) is NaN, never a stale earlier month.
    Returns a frame with a ``month`` column (month start) and the three ``me_`` columns.
    """
    d = pd.to_numeric(daily, errors="coerce").dropna().sort_index()
    d = d[d > 0]
    m = d.index.to_period("M").to_timestamp()
    g = d.groupby(m)
    mean, n = g.mean(), g.size()
    out = pd.DataFrame({
        "me_gap_last": g.last() / mean - 1,
        "me_gap_last5": g.apply(lambda s: s.tail(5).mean()) / mean - 1,
        "me_intramonth_vol": np.log(d).diff().groupby(m).std(),
    })
    out[n < min_days] = np.nan
    out = out.reindex(pd.date_range(out.index.min(), out.index.max() + pd.offsets.MonthBegin(1), freq="MS"))
    out = out.shift(1)
    out.index.name = "month"
    return out.reset_index()


def log_returns(price: pd.Series) -> pd.Series:
    p = price.clip(lower=1e-6)
    return np.log(p / p.shift(1))
