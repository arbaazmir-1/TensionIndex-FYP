"""Price series: FRED daily -> monthly mean, World Bank Pink Sheet monthly, Henry Hub."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import config
from ..timeindex import MONTH_COL, month_start


def load_fred_daily(path: Path, ffill: bool = True) -> pd.Series:
    """Daily FRED export (two columns: date, value) -> Series indexed by date, ffilled.

    ``ffill=False`` keeps only the days with a close (the month-end features use real closes)."""
    raw = pd.read_csv(path)
    raw.columns = ["date", "price"]
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    raw = raw.dropna(subset=["date"])
    raw["price"] = pd.to_numeric(raw["price"], errors="coerce")
    raw = raw.sort_values("date").reset_index(drop=True)
    if not ffill:
        return raw.dropna(subset=["price"]).set_index("date")["price"]
    raw["price"] = raw["price"].ffill()           # holidays inherit the previous price
    return raw.set_index("date")["price"]


def daily_to_monthly_mean(daily: pd.Series, *, drop_partial_last_month: bool = True,
                          min_days: int = config.MIN_TRADING_DAYS_FOR_MONTH) -> pd.Series:
    """Monthly mean of a daily series, indexed by month start.

    With ``drop_partial_last_month`` the final month is dropped when it holds fewer
    than ``min_days`` observations (the repo's June-2026 Brent was a 5-day average of
    98.70 against a true monthly mean of 85.40).
    """
    df = daily.to_frame("v")
    df[MONTH_COL] = month_start(df.index)
    g = df.groupby(MONTH_COL)["v"]
    monthly = g.mean().sort_index()
    if drop_partial_last_month and len(monthly):
        n_last = int(g.count().iloc[-1])
        if n_last < min_days:
            monthly = monthly.iloc[:-1]
    monthly.index.name = MONTH_COL
    return monthly


def load_brent_monthly(path: Path = config.FRED_BRENT_FILE, *, drop_partial_last_month: bool = True) -> pd.Series:
    return daily_to_monthly_mean(load_fred_daily(path), drop_partial_last_month=drop_partial_last_month).rename("price")


# ---------------------------------------------------------------------------
# World Bank Pink Sheet
# ---------------------------------------------------------------------------
def find_commodity_col(header_row, search_terms) -> int | None:
    for i, name in enumerate(header_row):
        if any(term.lower() in str(name).lower() for term in search_terms):
            return i
    return None


def _parse_pink_date(s) -> pd.Timestamp:
    try:
        s = str(s).strip()
        return pd.Timestamp(year=int(s[:4]), month=int(s[5:]), day=1)
    except Exception:
        return pd.NaT


def pink_sheet_updated_on(path: Path = config.PINK_SHEET_FILE) -> str:
    raw = pd.read_excel(path, sheet_name="Monthly Prices", header=None, nrows=4)
    return str(raw.iloc[3, 0])


def load_pink_sheet(path: Path = config.PINK_SHEET_FILE, *, specs=None, start=config.SAMPLE_START,
                    include_brent: bool = True) -> pd.DataFrame:
    """Monthly prices for the configured Pink Sheet commodities (columns = commodity keys).

    Values are forward-filled and the sample starts at ``start``.
    Adds a ``brent_wb`` validation column when ``include_brent``.
    """
    specs = specs or {k: v for k, v in config.COMMODITIES.items() if v.price_source == "pink_sheet"}
    raw = pd.read_excel(path, sheet_name="Monthly Prices", header=None)
    names = raw.iloc[4].tolist()
    rows = raw.iloc[6:].copy()
    rows.columns = range(len(rows.columns))
    rows[MONTH_COL] = rows[0].apply(_parse_pink_date)
    rows = rows[rows[MONTH_COL].notna()]

    out = pd.DataFrame({MONTH_COL: rows[MONTH_COL].values})
    fallbacks = {"wheat": 36, "natgas": 8}
    for key, spec in specs.items():
        col = find_commodity_col(names, spec.pink_sheet_terms)
        if col is None:
            col = fallbacks.get(key)
            print(f"WARNING: {key} column not found by name in Pink Sheet -- falling back to col {col}")
        out[key] = pd.to_numeric(rows[col], errors="coerce").values
    if include_brent:
        bcol = find_commodity_col(names, ("Crude oil, Brent",))
        if bcol is not None:
            out["brent_wb"] = pd.to_numeric(rows[bcol], errors="coerce").values
    out = out.sort_values(MONTH_COL).reset_index(drop=True)
    out = out[out[MONTH_COL] >= pd.Timestamp(start)].reset_index(drop=True)
    return out.ffill()


def load_henry_hub(path: Path = config.FRED_HENRY_HUB_FILE) -> pd.DataFrame:
    """Henry Hub monthly spot (FRED MHHNGSP): month + raw level. Features are built elsewhere."""
    raw = pd.read_csv(path)
    raw.columns = ["date", "henry_hub_price"]
    hh = pd.DataFrame({MONTH_COL: month_start(pd.to_datetime(raw["date"])),
                       "henry_hub_price": pd.to_numeric(raw["henry_hub_price"], errors="coerce")})
    return hh.sort_values(MONTH_COL).reset_index(drop=True)
