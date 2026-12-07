"""Assemble the Brent base frame and the per-commodity frames."""
from __future__ import annotations

import pandas as pd

from .. import config
from ..features.base import engineer_base_features
from ..features.columns import (base_feature_columns, commodity_feature_columns, finalise_features,
                                passthrough_columns)
from ..features.exog_features import exog_feature_frame
from ..features.price import brent_price_block, commodity_price_block
from ..features.tension import acled_features, emdat_features
from ..labels import make_targets
from ..timeindex import MONTH_COL

FILL_ZERO_COLS = (
    "total_events", "total_fatalities", "protest_count", "riot_count", "battle_count",
    "violence_against_civilians_count", "fatalities_rolling_3m", "fatalities_rolling_6m",
    "event_growth_rate", "conflict_intensity_score", "weighted_event_score",
    "disaster_count", "total_deaths", "total_affected", "disaster_severity_score", "disaster_growth_rate",
)


def build_base_frame(brent_monthly: pd.Series, acled_monthly: pd.DataFrame, emdat_monthly: pd.DataFrame,
                     exog_raw: dict, *, train_end: pd.Timestamp = config.TRAIN_END,
                     start: pd.Timestamp = config.SAMPLE_START,
                     month_end: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Brent-anchored monthly frame with conflict, disaster and exogenous features plus labels.

    Returns (frame, resolved label thresholds). The frame still contains contemporaneous
    columns; ``make_df_clean`` selects the model features.

    The country-level GPR (``gpr_countries``) and commodity disaster-exposure (``emdat_groups``)
    blocks are merged, forward-filled and zero-filled like the other exogenous columns.

    No look-ahead: the conflict and disaster min-max scales are fixed on months <= HPO_TRAIN_END,
    climatologies are expanding (see ``exog_feature_frame``), and months after a source's last
    month are carried forward instead of being read as "zero conflict". ``month_end`` (``features.price.month_end_block``) adds the
    month-end columns of the daily Brent series.
    """
    df = brent_price_block(brent_monthly).reset_index().rename(columns={brent_monthly.index.name or "index": MONTH_COL})
    if MONTH_COL not in df.columns:
        df = df.rename(columns={df.columns[0]: MONTH_COL})
    if month_end is not None:
        df = df.merge(month_end, on=MONTH_COL, how="left")
    acled = acled_features(acled_monthly, config.HPO_TRAIN_END)
    emdat = emdat_features(emdat_monthly, config.HPO_TRAIN_END)
    df = df.merge(acled, on=MONTH_COL, how="left").merge(emdat, on=MONTH_COL, how="left")
    df = df.sort_values(MONTH_COL).reset_index(drop=True)
    for col in FILL_ZERO_COLS:
        if col not in df.columns:
            continue
        src_end = (acled if col in acled.columns else emdat)[MONTH_COL].max()
        inside = df[MONTH_COL] <= src_end
        df.loc[inside, col] = df.loc[inside, col].fillna(0)
        df[col] = df[col].ffill()
    df = df[df[MONTH_COL] >= pd.Timestamp(start)].reset_index(drop=True)

    exog = exog_feature_frame(exog_raw)
    if not exog.empty:
        new_cols = [c for c in exog.columns if c not in df.columns]
        df = df.merge(exog[new_cols].reset_index(), on=MONTH_COL, how="left")
        df = df.sort_values(MONTH_COL).reset_index(drop=True)
        df[new_cols] = df[new_cols].ffill().fillna(0)

    targets, resolved = make_targets(df["monthly_return"], df[MONTH_COL], config.COMMODITIES["brent"], train_end)
    df = pd.concat([df, targets], axis=1)
    df = engineer_base_features(df)
    return df, resolved


def make_df_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Rows with a defined return, model feature list, ffill/zero/inf handling."""
    clean = df.dropna(subset=["monthly_return"]).copy()
    feat = base_feature_columns(clean)
    clean = finalise_features(clean, feat)
    return clean.reset_index(drop=True), feat


def assemble_commodity_frame(spec: config.CommoditySpec, pink_monthly: pd.DataFrame, base_clean: pd.DataFrame,
                             extra: pd.DataFrame | None, *, train_end: pd.Timestamp = config.TRAIN_END,
                             month_end: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list[str], dict]:
    """Wheat / NatGas frame: own-price block + inherited lagged tension and domain features + extras + labels.

    The ``gprc_`` and ``dis_`` blocks are inherited from the base frame (all of them lagged).
    """
    price = pink_monthly.set_index(MONTH_COL)[spec.key]
    pm = commodity_price_block(price, seasonal=spec.seasonal_lags, month=pink_monthly[MONTH_COL]).reset_index()
    pm = pm.rename(columns={pm.columns[0]: MONTH_COL})
    inherit = [MONTH_COL] + passthrough_columns(base_clean)
    merged = pm.merge(base_clean[inherit], on=MONTH_COL, how="left").sort_values(MONTH_COL).reset_index(drop=True)
    if extra is not None and not extra.empty:
        # the wheat extras repeat the harvest / planting flags of the price block
        extra = extra.drop(columns=[c for c in extra.columns if c != MONTH_COL and (c in merged.columns or c == "is_plant_q")])
        merged = merged.merge(extra, on=MONTH_COL, how="left")
    if month_end is not None:
        merged = merged.merge(month_end, on=MONTH_COL, how="left")
    targets, resolved = make_targets(merged["monthly_return"], merged[MONTH_COL], spec, train_end)
    merged = pd.concat([merged, targets], axis=1)
    merged = merged.dropna(subset=["monthly_return"]).copy()
    feat = commodity_feature_columns(merged)
    merged = finalise_features(merged, feat)
    return merged.reset_index(drop=True), feat, resolved
