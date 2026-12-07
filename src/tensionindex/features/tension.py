"""Conflict (ACLED) and disaster (EM-DAT) derived columns."""
from __future__ import annotations

import pandas as pd

EVENT_WEIGHTS = {
    "battle_count": 3.0, "violence_against_civilians_count": 2.0, "explosion_count": 2.0,
    "riot_count": 1.5, "protest_count": 1.0,
}


def minmax_0_100(raw: pd.Series, reference: pd.Series | None = None) -> pd.Series:
    """Min-max to 0-100. ``reference`` (default: the series itself) fixes the scale."""
    ref = raw if reference is None else reference
    mn, mx = ref.min(), ref.max()
    return ((raw - mn) / (mx - mn + 1e-8)) * 100


def weighted_event_score(monthly: pd.DataFrame) -> pd.Series:
    s = 0.0
    for col, w in EVENT_WEIGHTS.items():
        s = s + monthly[col] * w
    return s


def raw_conflict_intensity(monthly: pd.DataFrame) -> pd.Series:
    """Composite: 0.40 weighted events + 0.35 fatalities + 0.25 3m rolling fatalities."""
    roll3 = monthly["total_fatalities"].rolling(3, min_periods=1).mean()
    return weighted_event_score(monthly) * 0.40 + monthly["total_fatalities"] * 0.35 + roll3 * 0.25


def acled_features(monthly: pd.DataFrame, ref_end: pd.Timestamp) -> pd.DataFrame:
    """Adds rolling fatalities, growth/acceleration, weighted score and the min-max
    ``conflict_intensity_score`` (the GTI uses the coverage-invariant version in ``tensionindex.gti``).

    ``ref_end`` fixes the min-max scale on months <= ref_end, so no later month rescales the past."""
    m = monthly.sort_values("month").reset_index(drop=True).copy()
    m["fatalities_rolling_3m"] = m["total_fatalities"].rolling(3, min_periods=1).mean()
    m["fatalities_rolling_6m"] = m["total_fatalities"].rolling(6, min_periods=1).mean()
    m["event_growth_rate"] = m["total_events"].pct_change(fill_method=None).fillna(0)
    m["conflict_acceleration"] = m["event_growth_rate"].diff().fillna(0)
    m["weighted_event_score"] = weighted_event_score(m)
    raw = raw_conflict_intensity(m)
    m["conflict_intensity_score"] = minmax_0_100(raw, raw[m["month"] <= ref_end])
    return m


def emdat_features(monthly: pd.DataFrame, ref_end: pd.Timestamp) -> pd.DataFrame:
    m = monthly.sort_values("month").reset_index(drop=True).copy()
    m["disaster_growth_rate"] = m["disaster_count"].pct_change(fill_method=None).fillna(0)
    raw_sev = m["total_deaths"] * 0.5 + m["total_affected"] * 0.5
    m["disaster_severity_score"] = minmax_0_100(raw_sev, raw_sev[m["month"] <= ref_end])
    return m
