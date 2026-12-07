"""Pairwise Granger tests (F-test) with per-commodity Benjamini-Hochberg FDR.

Predictors are differenced (``dlog`` for GPR/GEPU levels, ``diff`` for the 0-100 disaster
score), the volatility proxy is demeaned, both directions are tested and NaN rows are dropped.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import grangercausalitytests

from .. import config
from .stationarity import adf_pvalue, make_stationary, volatility_proxy

COLUMNS = ["commodity", "predictor", "label", "channel", "direction", "y_kind", "y_transform", "x_transform",
           "adf_p_x", "adf_p_y", "lag", "f_stat", "p_value", "n_obs", "spec"]

DEFAULT_X_TRANSFORM = {"disaster_severity_score": "diff", "gpr_lag1": "dlog", "gepu_lag1": "dlog"}


def granger_pair(y: pd.Series, x: pd.Series, max_lag: int) -> list[dict]:
    """F-test p-values for x -> y at lags 1..max_lag on the rows where both are defined."""
    tmp = pd.DataFrame({"y": y, "x": x}).dropna()
    if len(tmp) < max_lag * 4 + 8:
        return []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gc = grangercausalitytests(tmp[["y", "x"]].values, maxlag=max_lag, verbose=False)
    out = []
    for lag in range(1, max_lag + 1):
        f, p = gc[lag][0]["ssr_ftest"][0], gc[lag][0]["ssr_ftest"][1]
        out.append({"lag": lag, "f_stat": float(f), "p_value": float(p), "n_obs": int(len(tmp) - lag)})
    return out


def run_granger_channel(prices: dict[str, pd.Series], predictors: pd.DataFrame, *, y_kind: str, max_lag: int,
                        channel: str, spec: str = "default", labels: dict | None = None) -> pd.DataFrame:
    """One channel (returns or volatility) for every commodity x predictor x lag.

    ``prices``: {key: month-indexed price Series}. ``predictors``: month-indexed frame of
    predictor levels (already lag-1 where the column name says so).
    """
    labels = labels or config.GC_PREDICTORS
    rows = []
    for key, px in prices.items():
        px = px.dropna().astype(float)
        lr = np.log(px.clip(lower=1e-6) / px.shift(1).clip(lower=1e-6))
        if y_kind == "return":
            y, y_tr = lr, "none"
        else:
            y, y_tr = volatility_proxy(lr, "abs_demeaned24"), "demean_rolling24"
        y = y.rename("y")
        for pcol, plabel in labels.items():
            if pcol not in predictors.columns:
                continue
            x_raw = predictors[pcol].reindex(y.index)
            x_tr = DEFAULT_X_TRANSFORM.get(pcol, "dlog" if pcol.startswith("gprc_") else "diff")
            x = make_stationary(x_raw, x_tr)
            adf_x, adf_y = adf_pvalue(x), adf_pvalue(y)
            for direction, yy, xx in (("x_to_y", y, x), ("y_to_x", x, y)):
                for r in granger_pair(yy, xx, max_lag):
                    rows.append({"commodity": key, "predictor": pcol, "label": plabel, "channel": channel,
                                 "direction": direction, "y_kind": y_kind, "y_transform": y_tr, "x_transform": x_tr,
                                 "adf_p_x": adf_x, "adf_p_y": adf_y, **r, "spec": spec})
    return pd.DataFrame(rows, columns=COLUMNS)


def bh_correct(df: pd.DataFrame, alpha: float = config.GRANGER_ALPHA,
               group: tuple = ("commodity", "channel", "direction", "spec")) -> pd.DataFrame:
    """Benjamini-Hochberg within each (commodity, channel, direction, spec) family, never pooled."""
    df = df.copy()
    df["fdr_reject"], df["p_bh"] = False, np.nan
    for _, idx in df.groupby(list(group)).groups.items():
        p = df.loc[idx, "p_value"].values
        if len(p) == 0:
            continue
        rej, p_corr, _, _ = multipletests(p, alpha=alpha, method="fdr_bh")
        df.loc[idx, "fdr_reject"] = rej
        df.loc[idx, "p_bh"] = p_corr
    df["alpha"] = alpha
    return df


def run_two_channel(prices: dict[str, pd.Series], predictors: pd.DataFrame, *, spec: str = "default",
                    alpha: float = config.GRANGER_ALPHA) -> pd.DataFrame:
    ch1 = run_granger_channel(prices, predictors, y_kind="return", max_lag=config.GRANGER_RETURN_LAGS,
                              channel="Channel 1 (returns)", spec=spec)
    ch2 = run_granger_channel(prices, predictors, y_kind="abs_return", max_lag=config.GRANGER_VOL_LAGS,
                              channel="Channel 2 (volatility)", spec=spec)
    return bh_correct(pd.concat([ch1, ch2], ignore_index=True), alpha=alpha)


def run_exposure(prices: dict[str, pd.Series], predictors: pd.DataFrame, exposure: dict | None = None,
                 alpha: float = config.GRANGER_ALPHA) -> pd.DataFrame:
    """Both channels and both directions for each commodity's own exposure predictor
    (``config.GC_EXPOSURE``), corrected as a separate family (spec ``exposure``)."""
    exposure = exposure or config.GC_EXPOSURE
    parts = []
    for key, px in prices.items():
        if key not in exposure or exposure[key][0] not in predictors.columns:
            continue
        col, lab = exposure[key]
        for y_kind, lags, channel in (("return", config.GRANGER_RETURN_LAGS, "Channel 1 (returns)"),
                                      ("abs_return", config.GRANGER_VOL_LAGS, "Channel 2 (volatility)")):
            parts.append(run_granger_channel({key: px}, predictors, y_kind=y_kind, max_lag=lags, channel=channel,
                                             spec="exposure", labels={col: lab}))
    if not parts:
        return pd.DataFrame(columns=COLUMNS)
    return bh_correct(pd.concat(parts, ignore_index=True), alpha=alpha)


def survivors(df: pd.DataFrame, spec: str = "default", direction: str = "x_to_y") -> pd.DataFrame:
    d = df[(df["spec"] == spec) & (df["direction"] == direction) & df["fdr_reject"]]
    return d.sort_values(["commodity", "p_bh"]).reset_index(drop=True)


def predictor_frame(base_clean: pd.DataFrame) -> pd.DataFrame:
    wanted = list(config.GC_PREDICTORS) + [c for c, _ in config.GC_EXPOSURE.values()]
    cols = [c for c in dict.fromkeys(wanted) if c in base_clean.columns]
    return base_clean.set_index("month")[cols]
