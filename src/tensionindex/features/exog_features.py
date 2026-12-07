"""Exogenous feature frame, per source.

Everything here is built off ``shift(1)`` or deeper, so a feature at month t never sees
month t. Country-level GPR and commodity disaster exposure are built alongside the global series.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from .lagged import _lag_roll_z, expanding_month_climatology


def gprc_selection(available) -> tuple[list[str], dict[str, list[str]]]:
    """Resolve the wanted GPRC country sets against the columns the export carries.

    Returns (countries, groups): ``countries`` is the de-duplicated union of the oil,
    wheat and gas sets after applying ``config.GPRC_FALLBACK`` for absent countries,
    ``groups`` maps a group name to the members present in the export.
    """
    avail = {str(c).strip().upper() for c in available}

    def pick(wanted) -> list[str]:
        out: list[str] = []
        for iso in wanted:
            iso = iso.upper()
            chosen = iso if iso in avail else config.GPRC_FALLBACK.get(iso)
            if chosen and chosen in avail and chosen not in out:
                out.append(chosen)
        return out

    countries: list[str] = []
    for wanted in (config.GPRC_OIL_COUNTRIES, config.GPRC_WHEAT_COUNTRIES, config.GPRC_GAS_COUNTRIES):
        for iso in pick(wanted):
            if iso not in countries:
                countries.append(iso)
    groups = {name: [c.upper() for c in members if c.upper() in avail]
              for name, members in config.GPRC_GROUP_SETS.items()}
    return countries, {k: v for k, v in groups.items() if v}


def gprc_feature_frame(gprc: pd.DataFrame, gpr_global: pd.Series | None = None) -> pd.DataFrame:
    """Lagged country-level geopolitical risk blocks for the commodity exposure sets.

    ``gprc`` is month-indexed with ISO3 columns (``exogenous.load_gpr_countries``).
    Per country and per group mean: lag1, lag2, roll3m, zscore, spike. When the global
    GPR index is supplied, a ``gprc_share_*`` block adds the country's share of global
    geopolitical attention (country index / global index), also lagged.
    """
    gprc = gprc.sort_index()
    countries, groups = gprc_selection(gprc.columns)
    levels: dict[str, pd.Series] = {}
    for iso in countries:
        levels[iso.lower()] = pd.to_numeric(gprc[iso], errors="coerce")
    for name, members in groups.items():
        levels[name] = gprc[members].apply(pd.to_numeric, errors="coerce").mean(axis=1)

    frames = [_lag_roll_z(s, f"gprc_{name}", lags=(1, 2), roll=3) for name, s in levels.items()]
    if gpr_global is not None and len(gpr_global):
        g = pd.to_numeric(pd.Series(gpr_global), errors="coerce").reindex(gprc.index)
        denom = g.where(g > 0)                      # a zero or missing global index yields NaN, not inf
        frames += [_lag_roll_z(s / denom, f"gprc_share_{name}", lags=(1, 2), roll=3, add_spike=False)
                   for name, s in levels.items()]
    if not frames:
        return pd.DataFrame(index=gprc.index)
    out = pd.concat(frames, axis=1)
    out.index.name = gprc.index.name or "month"
    return out


def disaster_group_feature_frame(groups_monthly: pd.DataFrame,
                                 prefixes: dict[str, str] | None = None) -> pd.DataFrame:
    """Lagged disaster-exposure features per commodity group.

    ``groups_monthly`` is the month-indexed panel from ``emdat.monthly_emdat_by_group``.
    Per group and per measure (event count, log1p deaths, log1p affected): lag1, lag2,
    roll3m mean, rolling 12m sum and a rolling z-score with a spike flag. Nothing is
    min-max scaled over the full sample; the level of every measure is its raw
    count (or its log1p) and only the z-scores are standardised, on a trailing window.
    """
    prefixes = config.DISASTER_GROUP_PREFIX if prefixes is None else prefixes

    def level(col: str) -> pd.Series:
        return pd.to_numeric(groups_monthly[col], errors="coerce").fillna(0.0)

    frames: list[pd.DataFrame] = []
    for group, prefix in prefixes.items():
        cols = {m: f"{group}_{m}" for m in ("disaster_count", "total_deaths", "total_affected")}
        if cols["disaster_count"] not in groups_monthly.columns:
            continue
        measures = {
            "count": level(cols["disaster_count"]),
            "deaths_log": np.log1p(level(cols["total_deaths"]).clip(lower=0)),
            "affected_log": np.log1p(level(cols["total_affected"]).clip(lower=0)),
        }
        for mname, s in measures.items():
            blk = _lag_roll_z(s, f"{prefix}{mname}", lags=(1, 2), roll=3)
            blk[f"{prefix}{mname}_roll12m_sum"] = s.shift(1).rolling(12, min_periods=1).sum()
            frames.append(blk)
    if not frames:
        return pd.DataFrame(index=groups_monthly.index)
    out = pd.concat(frames, axis=1)
    out.index.name = groups_monthly.index.name or "month"
    return out


def exog_feature_frame(raw: dict) -> pd.DataFrame:
    """Build the exogenous features from raw level series.

    ``raw`` keys: gpr (DataFrame GPR/GPRT/GPRA), gepu, inventories, enso, fao (fpi/cereals),
    rig, vix. Missing keys are skipped. Returns a month-indexed DataFrame (outer join
    of all sources); the caller merges it into the base frame and ffill/zero-fills.

    The ``gpr_countries`` and ``emdat_groups`` keys add the country-level GPR and commodity
    disaster-exposure blocks. Inventory and ENSO anomalies are taken against an expanding
    calendar-month climatology (months <= t only), so no later data reaches an earlier row.
    """
    frames: list[pd.DataFrame] = []

    if "gpr" in raw:
        gpr = raw["gpr"].sort_index()
        for col, pref in (("GPR", "gpr"), ("GPRT", "gprt"), ("GPRA", "gpra")):
            frames.append(_lag_roll_z(gpr[col], pref))

    if "gepu" in raw:
        frames.append(_lag_roll_z(raw["gepu"].sort_index(), "gepu", lags=(1, 2)))

    if "inventories" in raw:
        inv = raw["inventories"].sort_index()
        clim = expanding_month_climatology(inv)
        frames.append(pd.DataFrame({
            "inventory_chg_1m": inv.diff(1).shift(1),
            "inventory_chg_3m": inv.diff(3).shift(1),
            "inventory_seasonal_surprise": (inv - clim).shift(1),
        }, index=inv.index))

    if "enso" in raw:
        sst = raw["enso"].sort_index()
        anom = sst - expanding_month_climatology(sst)
        frames.append(pd.DataFrame({
            "enso_lag1": anom.shift(1), "enso_lag6": anom.shift(6), "enso_lag9": anom.shift(9),
            "la_nina_lag1": (anom.shift(1) < -0.5).astype(float),
            "el_nino_lag1": (anom.shift(1) > 0.5).astype(float),
        }, index=anom.index))

    if "fao" in raw:
        fao = raw["fao"].sort_index()
        fpi, cer = fao["fpi"], fao["cereals"]
        frames.append(pd.DataFrame({
            "fao_fpi_lag1": fpi.shift(1), "fao_fpi_pct1m": fpi.pct_change(1).shift(1),
            "fao_fpi_pct3m": fpi.pct_change(3).shift(1),
            "fao_cereals_lag1": cer.shift(1), "fao_cereals_pct1m": cer.pct_change(1).shift(1),
            "fao_cereals_pct3m": cer.pct_change(3).shift(1),
        }, index=fao.index))

    if "rig" in raw:
        rig = raw["rig"].sort_index()
        r1 = rig.shift(1)
        frames.append(pd.DataFrame({
            "rig_lag1": r1, "rig_lag3": rig.shift(3), "rig_count_chg_3m": rig.diff(3).shift(1),
            "rig_zscore": (r1 - r1.rolling(12, min_periods=3).mean()) / r1.rolling(12, min_periods=3).std().replace(0, 1e-8),
        }, index=rig.index))

    if "vix" in raw:
        vix = raw["vix"].sort_index()
        vf = _lag_roll_z(vix, "vix", lags=(1, 2), add_spike=False)
        vf["vix_spike"] = (vix.shift(1) > 30).astype(float)
        frames.append(vf)

    if "gpr_countries" in raw:
        gpr_global = None
        if "gpr" in raw and "GPR" in getattr(raw["gpr"], "columns", ()):
            gpr_global = raw["gpr"]["GPR"]
        frames.append(gprc_feature_frame(raw["gpr_countries"], gpr_global))
    if "emdat_groups" in raw:
        frames.append(disaster_group_feature_frame(raw["emdat_groups"]))

    if not frames:
        return pd.DataFrame()
    out = frames[0]
    for f in frames[1:]:
        out = out.join(f, how="outer")
    out.index.name = "month"
    return out.sort_index()
