"""EM-DAT disasters -> monthly aggregates."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import config
from ..timeindex import MONTH_COL

YEAR_COL, MONTH_SRC_COL = "Start Year", "Start Month"
DEATHS_COL, AFFECTED_COL = "Total Deaths", "Total Affected"
ISO_COL, COUNTRY_COL, TYPE_COL = "ISO", "Country", "Disaster Type"


def load_emdat(path: Path = config.EMDAT_FILE, sheet: str = "EM-DAT Data") -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=sheet, engine="openpyxl")


def _with_month(emdat: pd.DataFrame) -> pd.DataFrame:
    """Copy of the raw rows with a canonical ``month`` column and numeric impacts.

    Rows without a start year are dropped; a missing start month becomes January.
    """
    w = emdat.dropna(subset=[YEAR_COL]).copy()
    w[YEAR_COL] = pd.to_numeric(w[YEAR_COL], errors="coerce")
    w = w.dropna(subset=[YEAR_COL])
    w[YEAR_COL] = w[YEAR_COL].astype(int)
    if MONTH_SRC_COL in w.columns:
        w[MONTH_SRC_COL] = pd.to_numeric(w[MONTH_SRC_COL], errors="coerce").fillna(1).clip(1, 12).astype(int)
    else:
        w[MONTH_SRC_COL] = 1
    w[MONTH_COL] = pd.to_datetime(
        w[YEAR_COL].astype(str) + "-" + w[MONTH_SRC_COL].astype(str).str.zfill(2) + "-01")
    for col in (DEATHS_COL, AFFECTED_COL):
        w[col] = pd.to_numeric(w[col], errors="coerce").fillna(0) if col in w.columns else 0
    return w


def monthly_emdat(emdat: pd.DataFrame) -> pd.DataFrame:
    """Monthly disaster_count, total_deaths, total_affected (month from Start Year/Month)."""
    w = _with_month(emdat)
    monthly = w.groupby(MONTH_COL).agg(
        disaster_count=(MONTH_COL, "count"),
        total_deaths=(DEATHS_COL, "sum"),
        total_affected=(AFFECTED_COL, "sum"),
    ).reset_index()
    return monthly.sort_values(MONTH_COL).reset_index(drop=True)


def _group_mask(w: pd.DataFrame, iso: tuple[str, ...], types: tuple[str, ...]) -> pd.Series:
    """Rows whose country is in ``iso`` and whose disaster type is in ``types``.

    Country matching prefers the ISO3 column and falls back to ``Country``; both sides
    are upper-cased. Disaster types are matched case-insensitively. An empty selector
    means "do not filter on that dimension".
    """
    mask = pd.Series(True, index=w.index)
    if iso:
        col = ISO_COL if ISO_COL in w.columns else COUNTRY_COL
        if col in w.columns:
            wanted = {str(c).strip().upper() for c in iso}
            mask &= w[col].astype(str).str.strip().str.upper().isin(wanted)
    if types and TYPE_COL in w.columns:
        wanted_t = {str(t).strip().casefold() for t in types}
        mask &= w[TYPE_COL].astype(str).str.strip().str.casefold().isin(wanted_t)
    return mask


def monthly_emdat_by_group(emdat: pd.DataFrame,
                           groups: dict[str, dict] | None = None) -> pd.DataFrame:
    """Monthly disaster exposure per commodity group.

    ``groups`` maps a group name to ``{"iso": [ISO3, ...], "types": [Disaster Type, ...]}``
    (``config.DISASTER_EXPOSURE_GROUPS`` by default). The result is indexed by ``month``
    over a gap-free monthly range and carries ``<group>_disaster_count``,
    ``<group>_total_deaths`` and ``<group>_total_affected``; months with no qualifying
    disaster are zero, not missing, so rolling statistics are well defined.

    Impacts stay on their raw scale (no full-sample min-max).
    """
    groups = config.DISASTER_EXPOSURE_GROUPS if groups is None else groups
    w = _with_month(emdat)
    if w.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], name=MONTH_COL))
    index = pd.date_range(w[MONTH_COL].min(), w[MONTH_COL].max(), freq="MS", name=MONTH_COL)

    out = pd.DataFrame(index=index)
    for name, spec in groups.items():
        iso = tuple(spec.get("iso") or spec.get("countries") or ())
        types = tuple(spec.get("types") or ())
        sel = w[_group_mask(w, iso, types)]
        agg = sel.groupby(MONTH_COL).agg(
            disaster_count=(MONTH_COL, "count"),
            total_deaths=(DEATHS_COL, "sum"),
            total_affected=(AFFECTED_COL, "sum"),
        ).reindex(index).fillna(0.0)
        out[f"{name}_disaster_count"] = agg["disaster_count"].astype(float)
        out[f"{name}_total_deaths"] = agg["total_deaths"].astype(float)
        out[f"{name}_total_affected"] = agg["total_affected"].astype(float)
    return out
