"""``python -m tensionindex data-freshness``: last month per raw source, with warnings."""
from __future__ import annotations

from datetime import date

import pandas as pd

from .. import config
from . import exogenous, prices


def last_months() -> dict:
    out: dict[str, dict] = {}

    def put(name, last, note=""):
        out[name] = {"last_month": None if last is None or pd.isna(last) else pd.Timestamp(last).strftime("%Y-%m"), "note": note}

    try:
        b = prices.load_fred_daily(config.FRED_BRENT_FILE)
        full = prices.daily_to_monthly_mean(b, drop_partial_last_month=False)
        cut = prices.daily_to_monthly_mean(b, drop_partial_last_month=True)
        put("fred_brent (daily)", cut.index.max(), "" if full.index.max() == cut.index.max()
            else f"partial month {full.index.max():%Y-%m} dropped ({int(b[b.index >= full.index.max()].count())} trading days)")
    except Exception as e:  # noqa: BLE001
        put("fred_brent (daily)", None, f"ERROR {e}")
    try:
        pk = prices.load_pink_sheet()
        put("pink_sheet (wheat, natgas)", pk["month"].max(), prices.pink_sheet_updated_on())
    except Exception as e:  # noqa: BLE001
        put("pink_sheet (wheat, natgas)", None, f"ERROR {e}")
    for key, spec in config.COMMODITIES.items():
        if spec.daily_file and spec.daily_file != config.FRED_BRENT_FILE.name:
            try:
                d = prices.load_fred_daily(config.DATA_RAW / spec.daily_file, ffill=False)
                put(f"{spec.daily_file} (daily, {key})", d.index.max(), "refresh-data --source fut_wheat,fut_ttf")
            except Exception as e:  # noqa: BLE001
                put(f"{spec.daily_file} (daily, {key})", None, f"ERROR {e}")
    try:
        put("fred_gas (Henry Hub)", prices.load_henry_hub()["month"].max())
    except Exception as e:  # noqa: BLE001
        put("fred_gas (Henry Hub)", None, f"ERROR {e}")
    for name, fn in exogenous.LOADERS.items():
        try:
            put(f"exog.{name}", fn().index.max())
        except Exception as e:  # noqa: BLE001
            put(f"exog.{name}", None, f"ERROR {type(e).__name__}: {str(e)[:60]}")
    try:
        import glob
        ev = pd.concat([pd.read_csv(f, usecols=["event_date"]) for f in glob.glob(str(config.DATA_RAW / "acled_*.csv"))])
        last = pd.to_datetime(ev["event_date"]).max()
        complete = (last - pd.offsets.MonthBegin(1)).replace(day=1) if last.day < 28 else last.replace(day=1)
        put("acled", complete, f"last event {last.date()}; needs ACLED credentials to refresh")
    except Exception as e:  # noqa: BLE001
        put("acled", None, f"ERROR {e}")
    try:
        from .emdat import load_emdat, monthly_emdat
        m = monthly_emdat(load_emdat())
        put("emdat", m["month"].max(), "placeholder rows may extend beyond real data; needs EM-DAT login to refresh")
    except Exception as e:  # noqa: BLE001
        put("emdat", None, f"ERROR {e}")
    return out


def report() -> str:
    today = pd.Timestamp(date.today()).to_period("M")
    rows = last_months()
    lines = [f"data freshness as of {today}", ""]
    for k, v in rows.items():
        lm = v["last_month"]
        lag = "" if lm is None else f"({(today - pd.Period(lm, 'M')).n} months behind)"
        warn = " <-- STALE" if lm is not None and (today - pd.Period(lm, "M")).n > 3 else ""
        lines.append(f"  {k:28s} {lm or '-':8s} {lag:20s} {v['note']}{warn}")
    return "\n".join(lines)
