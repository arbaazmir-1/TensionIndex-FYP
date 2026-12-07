"""Commodity-specific extra features: Henry Hub + EU storage for NatGas."""
from __future__ import annotations

import pandas as pd

from ..timeindex import MONTH_COL


def henry_hub_features(hh: pd.DataFrame) -> pd.DataFrame:
    """Henry Hub momentum and volatility, all lagged. The month-t price level (an average only
    known at the END of month t) enters as its lag."""
    hh = hh.sort_values(MONTH_COL).reset_index(drop=True).copy()
    ret = hh["henry_hub_price"].pct_change()
    hh["hh_mom_1m"] = ret.shift(1)
    hh["hh_mom_3m"] = ret.rolling(3, min_periods=1).mean().shift(1)
    hh["hh_vol_3m"] = ret.rolling(3, min_periods=2).std().shift(1)
    hh["henry_hub_lag1"] = hh["henry_hub_price"].shift(1)
    return hh.drop(columns=["henry_hub_price"])


def eu_storage_features(storage: pd.DataFrame) -> pd.DataFrame:
    """Lagged storage features; the contemporaneous level is dropped before merging. The seasonal
    deviation is measured against an expanding calendar-month mean (months <= t only)."""
    if storage is None or storage.empty:
        return pd.DataFrame(columns=[MONTH_COL])
    s = storage.sort_values(MONTH_COL).reset_index(drop=True).copy()
    lvl = s["eu_gas_storage_full"]
    s["storage_lag1"] = lvl.shift(1)
    s["storage_lag3"] = lvl.shift(3)
    s["storage_change"] = lvl.diff(1).shift(1)
    s["storage_yoy"] = lvl.diff(12).shift(1)
    mo = s[MONTH_COL].dt.month
    clim = lvl.groupby(mo).transform(lambda x: x.expanding().mean())
    s["storage_seasonal_dev_lag1"] = (lvl - clim).shift(1)
    return s.drop(columns=["eu_gas_storage_full"])


def natgas_extra_features(hh: pd.DataFrame, storage: pd.DataFrame | None) -> pd.DataFrame:
    extra = henry_hub_features(hh).merge(eu_storage_features(storage), on=MONTH_COL, how="left")
    mo = extra[MONTH_COL].dt.month
    extra["is_winter"] = mo.isin([11, 12, 1, 2, 3]).astype(float)
    extra["is_summer"] = mo.isin([6, 7, 8]).astype(float)
    if "storage_lag1" in extra.columns:
        extra["winter_fill_risk"] = extra["is_winter"] * (100 - extra["storage_lag1"].fillna(50))
    return extra
