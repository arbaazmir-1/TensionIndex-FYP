"""Brent base-frame feature engineering."""
from __future__ import annotations

import numpy as np
import pandas as pd

LAG_PERIODS = (1, 2, 3, 6)
BASE_LAG_COLS = ("total_events", "total_fatalities", "conflict_intensity_score",
                 "disaster_count", "disaster_severity_score", "price",
                 "rolling_volatility_3m", "monthly_return")
ROLL_COLS = ("total_events", "total_fatalities", "conflict_intensity_score",
             "disaster_severity_score", "price")
ZSCORE_COLS = ("total_events", "price", "conflict_intensity_score")
INTERACTION_SPECS = (
    ("gpr_x_conflict", "gpr_lag1", "conflict_intensity_score_lag1"),
    ("vix_x_volatility", "vix_lag1", "rolling_volatility_3m"),
    ("inventory_x_gpr", "inventory_chg_1m", "gpr_lag1"),
    ("rig_x_price_zscore", "rig_count_chg_3m", "price_zscore"),
    ("gepu_x_gpr", "gepu_lag1", "gpr_lag1"),
    ("enso_x_harvest", "enso_lag6", "is_harvest_q"),
)


def engineer_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lags, shifted rolling stats, z-scores, skew/kurt, seasonal columns, interactions."""
    df = df.copy()
    for col in BASE_LAG_COLS:
        if col in df.columns:
            for lag in LAG_PERIODS:
                df[f"{col}_lag{lag}"] = df[col].shift(lag)

    for col in ROLL_COLS:
        if col in df.columns:
            sh = df[col].shift(1)
            for w in (3, 6, 12):
                df[f"{col}_roll{w}m_mean"] = sh.rolling(w, min_periods=1).mean()
                df[f"{col}_roll{w}m_std"] = sh.rolling(w, min_periods=1).std().fillna(0)

    if {"conflict_intensity_score", "disaster_severity_score"} <= set(df.columns):
        df["conflict_x_disaster"] = df["conflict_intensity_score"] * df["disaster_severity_score"]
    if {"total_fatalities", "total_affected"} <= set(df.columns):
        df["fatalities_x_affected"] = df["total_fatalities"] * df["total_affected"]
    if {"conflict_intensity_score", "rolling_volatility_3m"} <= set(df.columns):
        df["conflict_x_volatility"] = df["conflict_intensity_score"] * df["rolling_volatility_3m"].fillna(0)

    for col in ZSCORE_COLS:
        if col in df.columns:
            sh = df[col].shift(1)
            rm = sh.rolling(12, min_periods=6).mean()
            rs = sh.rolling(12, min_periods=6).std().replace(0, 1e-8).fillna(1e-8)
            df[f"{col}_zscore"] = (sh - rm) / rs

    if "rolling_volatility_3m" in df.columns:
        vol_med = df["rolling_volatility_3m"].rolling(12, min_periods=6).median()
        df["volatility_regime"] = (df["rolling_volatility_3m"] > vol_med).astype(float)

    for col in ("monthly_return", "total_events"):
        if col in df.columns:
            sh = df[col].shift(1)
            df[f"{col}_skew_6m"] = sh.rolling(6, min_periods=3).skew()
            df[f"{col}_kurt_6m"] = sh.rolling(6, min_periods=3).kurt()

    if "event_growth_rate" in df.columns:
        df["conflict_acceleration"] = df["event_growth_rate"].diff()
    if "disaster_growth_rate" in df.columns:
        df["disaster_acceleration"] = df["disaster_growth_rate"].diff()

    mo = df["month"].dt.month
    df["calendar_month"] = mo
    df["quarter"] = df["month"].dt.quarter
    df["month_sin"] = np.sin(2 * np.pi * mo / 12)
    df["month_cos"] = np.cos(2 * np.pi * mo / 12)
    df["is_harvest_q"] = mo.isin([8, 9, 10]).astype(float)

    for out, a, b in INTERACTION_SPECS:
        if a in df.columns and b in df.columns:
            df[out] = df[a].fillna(0) * df[b].fillna(0)
    return df
