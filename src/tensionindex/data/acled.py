"""ACLED conflict events -> monthly aggregates."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .. import config
from ..timeindex import MONTH_COL, month_start

EVENT_TYPE_MAP = {
    "Protests": "protest_count",
    "Riots": "riot_count",
    "Battles": "battle_count",
    "Violence against civilians": "violence_against_civilians_count",
    "Explosions/Remote violence": "explosion_count",
    "Strategic developments": "strategic_count",
}
EVENT_COUNT_COLS = tuple(EVENT_TYPE_MAP.values())
KEEP_COLS = ("event_date", "fatalities", "event_type", "country")
ID_COL = "event_id_cnty"


def load_acled(files: Iterable[Path] = config.ACLED_FILES, *, by_event_id: bool = False) -> pd.DataFrame:
    """Concatenate the ACLED CSV exports.

    Reads only the four columns we use and drops duplicate rows on those.
    ``by_event_id=True`` reads those columns plus ``event_id_cnty`` and drops duplicates on the id
    only, so distinct events with the same date, type and fatalities all count (the GTI uses it).
    """
    parts = []
    for f in files:
        f = Path(f)
        if not f.exists():
            raise FileNotFoundError(f)
        if by_event_id:
            parts.append(pd.read_csv(f, usecols=[ID_COL, *KEEP_COLS], low_memory=False, encoding="utf-8-sig"))
        else:
            parts.append(pd.read_csv(f, usecols=list(KEEP_COLS), low_memory=False))
    acled = pd.concat(parts, ignore_index=True)
    acled = acled.drop_duplicates(ID_COL) if by_event_id else acled.drop_duplicates()
    out = acled[[c for c in KEEP_COLS if c in acled.columns]].copy()
    out["event_date"] = pd.to_datetime(out["event_date"], errors="coerce")
    out = out.dropna(subset=["event_date"])
    out["fatalities"] = pd.to_numeric(out["fatalities"], errors="coerce").fillna(0)
    return out.reset_index(drop=True)


def monthly_acled(events: pd.DataFrame, *, drop_partial_last_month: bool = False,
                  countries: Iterable[str] | None = None) -> pd.DataFrame:
    """Monthly totals: events, fatalities, per-type counts, countries covered.

    ``drop_partial_last_month`` removes the final month when the export ends
    before that month's last day (the export's last event date decides).
    ``countries`` restricts to a fixed country set (coverage-invariant GTI).
    """
    ev = events
    if countries is not None:
        ev = ev[ev["country"].isin(set(countries))]
    ev = ev.copy()
    ev[MONTH_COL] = month_start(ev["event_date"])

    monthly = ev.groupby(MONTH_COL).agg(
        total_events=("event_date", "count"),
        total_fatalities=("fatalities", "sum"),
    ).reset_index()

    ev_counts = ev.groupby([MONTH_COL, "event_type"]).size().reset_index(name="n")
    ev_counts["event_type"] = ev_counts["event_type"].map(EVENT_TYPE_MAP).fillna("other_count")
    ev_pivot = ev_counts.pivot_table(index=MONTH_COL, columns="event_type", values="n",
                                     aggfunc="sum", fill_value=0).reset_index()
    ev_pivot.columns.name = None
    monthly = monthly.merge(ev_pivot, on=MONTH_COL, how="left")
    for col in EVENT_COUNT_COLS:
        monthly[col] = monthly[col].fillna(0) if col in monthly.columns else 0
    if "other_count" in monthly.columns:
        monthly["other_count"] = monthly["other_count"].fillna(0)

    if "country" in ev.columns:
        cov = ev.groupby(MONTH_COL)["country"].nunique().rename("n_countries_covered").reset_index()
        monthly = monthly.merge(cov, on=MONTH_COL, how="left")

    monthly = monthly.sort_values(MONTH_COL).reset_index(drop=True)

    if drop_partial_last_month and len(monthly):
        last_event = ev["event_date"].max()
        last_month_end = (last_event + pd.offsets.MonthEnd(0)).normalize()
        if last_event.normalize() < last_month_end:
            monthly = monthly.iloc[:-1].reset_index(drop=True)
    return monthly


def country_month_fatalities(events: pd.DataFrame, countries: Iterable[str]) -> pd.DataFrame:
    """Event-level fatalities, month x country, for a fixed country set."""
    ev = events[events["country"].isin(set(countries))]
    return ev.groupby([month_start(ev["event_date"]).rename(MONTH_COL), "country"])["fatalities"].sum().unstack(fill_value=0)


HDX_COLS = ("Country", "Month", "Year", "Events", "Fatalities")


def load_hdx_fatalities(path: Path = config.ACLED_HDX_FILE,
                        countries: Iterable[str] = config.ACLED_STABLE_COUNTRIES) -> pd.DataFrame:
    """ACLED's public HDX aggregates as fatalities, month x country, complete months only.

    Sheets carrying ``HDX_COLS`` are stacked (admin rows sum to country-months); licence rows
    have no Country. Countries absent from the file are absent from the columns."""
    sheets = pd.read_excel(path, sheet_name=None)
    parts = [s[list(HDX_COLS)] for s in sheets.values() if set(HDX_COLS) <= set(s.columns)]
    if not parts:
        raise ValueError(f"{Path(path).name}: no sheet with columns {HDX_COLS}")
    df = pd.concat(parts, ignore_index=True).dropna(subset=["Country"])
    df[MONTH_COL] = pd.to_datetime(df["Month"] + " " + df["Year"].astype(int).astype(str), format="%B %Y")
    last = df[MONTH_COL].max()       # ponytail: the export always ends in the current, partial month
    df = df[df["Country"].isin(set(countries)) & (df[MONTH_COL] < last)]
    return df.pivot_table(index=MONTH_COL, columns="Country", values="Fatalities", aggfunc="sum", fill_value=0)


def coverage_by_year(events: pd.DataFrame) -> pd.DataFrame:
    """Countries, events and fatalities per calendar year (documents the coverage artefact)."""
    y = events["event_date"].dt.year
    return events.groupby(y).agg(countries=("country", "nunique"),
                                 events=("event_date", "size"),
                                 fatalities=("fatalities", "sum")).rename_axis("year")


def stable_countries(events: pd.DataFrame, years: tuple[int, int] = config.GTI_GLOBAL_YEARS,
                     start: pd.Timestamp = config.GTI_GLOBAL_START) -> list[str]:
    """Countries with events in every year ``years[0]..years[1]`` whose first event falls in ``start``'s
    month or earlier, so coverage that begins later cannot inflate the index. Seas and oceans
    (ACLED's international waters) are not countries."""
    first = events.groupby("country")["event_date"].min()
    seen = events.groupby("country")["event_date"].agg(lambda d: set(d.dt.year))
    want = set(range(years[0], years[1] + 1))
    cut = pd.Timestamp(start) + pd.offsets.MonthBegin(1)
    return sorted(c for c in first.index if want <= seen[c] and first[c] < cut
                  and not str(c).endswith((" Ocean", " Sea")))


def late_starters(events: pd.DataFrame, start: pd.Timestamp = config.GTI_GLOBAL_START) -> dict[str, str]:
    """Countries whose first event comes after ``start``'s month, with that first month."""
    first = events.groupby("country")["event_date"].min()
    late = first[first >= pd.Timestamp(start) + pd.offsets.MonthBegin(1)].sort_values()
    return {c: d.strftime("%Y-%m") for c, d in late.items() if not str(c).endswith((" Ocean", " Sea"))}
