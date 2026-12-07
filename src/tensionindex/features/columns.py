"""Which columns are features (exclusions and the wheat/NatGas pass-through rules)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config

CONTEMPORANEOUS_EXCL = frozenset({
    "total_events", "total_fatalities", "protest_count", "riot_count", "battle_count",
    "violence_against_civilians_count", "explosion_count", "strategic_count", "other_count",
    "weighted_event_score", "event_growth_rate", "conflict_acceleration",
    "conflict_intensity_score", "disaster_count", "total_deaths", "total_affected",
    "disaster_severity_score", "disaster_growth_rate", "disaster_acceleration",
    "fatalities_rolling_3m", "fatalities_rolling_6m",
    "conflict_x_disaster", "fatalities_x_affected", "conflict_x_volatility",
    "n_countries_covered",
})
#: every label column any commodity spec declares (``labels.make_targets`` writes them all
#: onto the frame, so each one must be subtracted from the feature list)
TARGET_COLS = tuple(dict.fromkeys(name for spec in config.COMMODITIES.values() for name in spec.labels))
BASE_EXCLUDE = frozenset({"month", "year_month", "date", "price", "monthly_return",
                          "calendar_month", "quarter", "brent_wb", *TARGET_COLS}) | CONTEMPORANEOUS_EXCL
COMMODITY_EXCLUDE = frozenset({"month", "year_month", "price", "monthly_return", *TARGET_COLS})
DROP_PREFIXES = ("rig_",)   # rig_count.xlsx covers 2024+ only

CONFLICT_DISASTER_STEMS = ("conflict_intensity_score", "disaster_severity_score", "total_events",
                           "total_fatalities", "disaster_count", "total_deaths", "total_affected")
#: country-level GPR and commodity disaster-exposure blocks
EXTENDED_STEMS = ("gprc_", "dis_")
DOMAIN_STEMS = ("vix_", "gpr_", "gprt_", "gpra_", "gepu_", "enso_", "la_nina_", "el_nino_", "fao_",
                "inventory_", *EXTENDED_STEMS)


def base_feature_columns(df: pd.DataFrame, *, drop_prefixes=DROP_PREFIXES) -> list[str]:
    cols = [c for c in df.columns if c not in BASE_EXCLUDE and df[c].dtype.kind in "fiu"]
    return [c for c in cols if not c.startswith(tuple(drop_prefixes))]


def commodity_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in COMMODITY_EXCLUDE and df[c].dtype.kind in "fiu"]


def is_lagged_tension_feat(c: str) -> bool:
    if not any(c.startswith(s) for s in CONFLICT_DISASTER_STEMS):
        return False
    return any(tok in c for tok in ("lag", "roll", "zscore", "skew", "kurt"))


def is_domain_feat(c: str) -> bool:
    return any(c.startswith(s) for s in DOMAIN_STEMS)


def passthrough_columns(base_clean: pd.DataFrame) -> list[str]:
    """Columns of the Brent base frame that wheat/NatGas frames may inherit."""
    cols = [c for c in base_clean.columns if is_lagged_tension_feat(c) or is_domain_feat(c)]
    return cols + [c for c in ("month_sin", "month_cos") if c in base_clean.columns]


def finalise_features(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Forward-fill then zero-fill, replace inf.

    Month-end columns are left as they are: before a daily series starts (TTF in late 2017) they
    are missing, not zero, and the scaler imputes them after scaling (classify.preprocess).
    """
    df = df.copy()
    fill = [c for c in cols if not c.startswith(config.MONTH_END_PREFIX)]
    df[fill] = df[fill].ffill().fillna(0)
    df[cols] = df[cols].replace([np.inf, -np.inf], 0)
    return df


def is_realtime_unavailable(c: str) -> bool:
    """Columns whose values were not known at the end of month t-1 even though they are lagged:
    EM-DAT magnitudes (deaths / affected are final ex-post totals; about 85% of a month's deaths
    were not knowable at its end), the revised USDA world stocks (today's vintage, not the June
    WASDE of that year) and GEPU below lag 2 (published 2-6 weeks after the month ends)."""
    return ("disaster_severity_score" in c or "_deaths" in c or "_affected" in c
            or c.startswith("world_wheat_") or (c.startswith("gepu") and c != "gepu_lag2"))
