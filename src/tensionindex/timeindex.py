"""Single conversion point for the project's month keys.

Every frame emitted by this package carries a ``month`` column of dtype ``datetime64[ns]`` at
month start, and every CSV/JSON writes ``YYYY-MM-01``.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

MONTH_COL = "month"


def month_start(x):
    """Coerce a scalar or array-like of month-ish values to month-start Timestamps.

    Accepts ``'2024-11'``, ``'2024-11-01'``, ``'2024M11'`` (World Bank), ``Period``,
    ``Timestamp``, ``datetime64`` and mixed sequences of those.
    Returns a ``Timestamp`` for scalars and a ``Series`` (or ``DatetimeIndex`` for
    an Index input) otherwise. NaT propagates.
    """
    if isinstance(x, (pd.Period,)):
        return x.to_timestamp(how="start")
    if isinstance(x, (str, pd.Timestamp, np.datetime64)) or x is None:
        return _scalar_month_start(x)
    if isinstance(x, pd.PeriodIndex):
        return x.to_timestamp(how="start")
    if isinstance(x, pd.DatetimeIndex):
        return x.to_period("M").to_timestamp(how="start")
    if isinstance(x, pd.Index):
        return pd.DatetimeIndex([_scalar_month_start(v) for v in x])
    if isinstance(x, pd.Series):
        if isinstance(x.dtype, pd.PeriodDtype):
            return x.dt.to_timestamp(how="start")
        if pd.api.types.is_datetime64_any_dtype(x.dtype):
            return x.dt.to_period("M").dt.to_timestamp(how="start")
        return pd.Series([_scalar_month_start(v) for v in x], index=x.index, dtype="datetime64[ns]")
    if isinstance(x, Iterable):
        return pd.Series([_scalar_month_start(v) for v in x], dtype="datetime64[ns]")
    return _scalar_month_start(x)


def _scalar_month_start(v) -> pd.Timestamp:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return pd.NaT
    if isinstance(v, pd.Period):
        return v.to_timestamp(how="start")
    if isinstance(v, str):
        s = v.strip().replace("M", "-") if "M" in v.strip() and len(v.strip()) == 7 else v.strip()
        if len(s) == 7 and s[4] == "-":
            s = s + "-01"
        ts = pd.to_datetime(s, errors="coerce")
    else:
        ts = pd.to_datetime(v, errors="coerce")
    if pd.isna(ts):
        return pd.NaT
    return pd.Timestamp(year=ts.year, month=ts.month, day=1)


