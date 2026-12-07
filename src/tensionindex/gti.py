"""Global Tension Index.

``compute_gti`` builds the conflict sub-score on a fixed country set, per covered country-month,
normalised against a fixed reference window so new months never rescale history. Two series use
it: the headline global index (ACLED's global country set, from 2018) and the Africa long-run
index (the 46 countries ACLED has covered continuously since 2003, all in Africa).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .features.tension import minmax_0_100
from .timeindex import MONTH_COL

METHOD_DEFAULT = "stable46_fatalities_per_country_fixed_reference_2003_2019"
METHOD_GLOBAL = f"global{len(config.ACLED_GLOBAL_COUNTRIES)}_fatalities_per_country_fixed_reference_2018_2019"


def _ref_mask(month: pd.Series, reference=config.GTI_REFERENCE_WINDOW) -> pd.Series:
    lo, hi = reference
    return (month >= lo) & (month <= hi)


def raw_conflict_stable(m: pd.DataFrame) -> pd.Series:
    """Fatalities per covered country-month, 60% current + 40% trailing 3-month mean.

    Chosen over event counts because on the fixed country set event counts still grow
    ~10x 2005->2024 (reporting depth, protest coverage) while fatalities grow ~5x with the
    Sahel/Sudan/Ethiopia wars: corr with time 0.65 vs 0.92 (diagnostic in stage gti)."""
    fpc = m["total_fatalities"] / m["n_countries_covered"].clip(lower=1)
    return 0.6 * fpc + 0.4 * fpc.rolling(3, min_periods=1).mean()


def conflict_subscore(monthly_stable: pd.DataFrame, *, reference=config.GTI_REFERENCE_WINDOW) -> pd.DataFrame:
    """Coverage-invariant conflict score from the fixed-country monthly aggregate, scaled to
    0-100 by the reference-window range (values above 100 are possible and meaningful:
    'above the reference range')."""
    m = monthly_stable.sort_values(MONTH_COL).reset_index(drop=True)
    raw = raw_conflict_stable(m)
    ref = raw[_ref_mask(m[MONTH_COL], reference)]
    score = minmax_0_100(raw, reference=ref).clip(lower=0)
    return pd.DataFrame({MONTH_COL: m[MONTH_COL], "conflict_sub": score, "n_countries": m["n_countries_covered"]})


def disaster_subscore(emdat_monthly: pd.DataFrame, *, reference=config.GTI_REFERENCE_WINDOW) -> pd.DataFrame:
    raw = emdat_monthly["total_deaths"] * 0.5 + emdat_monthly["total_affected"] * 0.5
    ref = raw[_ref_mask(emdat_monthly[MONTH_COL], reference)]
    score = minmax_0_100(raw, reference=ref).clip(lower=0)
    return pd.DataFrame({MONTH_COL: emdat_monthly[MONTH_COL], "climate_sub": score})


def combine(conflict: pd.DataFrame, disaster: pd.DataFrame, *, method: str,
            w_conflict: float = config.GTI_W_CONFLICT, w_disaster: float = config.GTI_W_DISASTER) -> pd.DataFrame:
    """Left-join on conflict months (excludes EM-DAT placeholder months beyond ACLED coverage)."""
    g = conflict.merge(disaster, on=MONTH_COL, how="left").sort_values(MONTH_COL).reset_index(drop=True)
    g["conflict_sub"] = g["conflict_sub"].fillna(0)
    g["climate_sub"] = g["climate_sub"].fillna(0)
    g["gti"] = g["conflict_sub"] * w_conflict + g["climate_sub"] * w_disaster
    g["method"] = method
    return g


def compute_gti(monthly_stable: pd.DataFrame, emdat_monthly: pd.DataFrame, *,
                reference=config.GTI_REFERENCE_WINDOW, start=config.SAMPLE_START,
                method: str = METHOD_DEFAULT, disaster_reference=None) -> pd.DataFrame:
    """``reference`` scales the conflict sub-score; the disaster sub-score uses ``disaster_reference``
    (default: the same window; EM-DAT is global throughout, so the global series keeps 2003-2019)."""
    conflict = conflict_subscore(monthly_stable, reference=reference)
    disaster = disaster_subscore(emdat_monthly, reference=disaster_reference or reference)
    g = combine(conflict, disaster, method=method)
    return g[g[MONTH_COL] >= pd.Timestamp(start)].reset_index(drop=True)


ESTIMATE_SOURCE = "ACLED monthly aggregates (HDX), scaled per country to the event-level fatalities"


def hdx_ratios(event_pc: pd.DataFrame, hdx_pc: pd.DataFrame, end, window: int = config.GTI_ESTIMATE_WINDOW) -> pd.Series:
    """Per country: event-level / HDX fatalities over the ``window`` months ending at ``end``;
    the pooled ratio where either sum is zero."""
    months = pd.date_range(end=pd.Timestamp(end), periods=window, freq="MS")
    if not months.isin(hdx_pc.index).all():
        raise ValueError(f"HDX aggregates do not cover {months[0]:%Y-%m} to {months[-1]:%Y-%m}")
    ev = event_pc.reindex(index=months, columns=hdx_pc.columns, fill_value=0).sum()
    hx = hdx_pc.loc[months].sum()
    pooled = ev.sum() / hx.sum()
    return (ev / hx.where(hx > 0)).where((ev > 0) & (hx > 0), pooled)


def compute_gti_extended(monthly_stable: pd.DataFrame, event_pc: pd.DataFrame, hdx_pc: pd.DataFrame,
                         emdat_monthly: pd.DataFrame, *, window: int = config.GTI_ESTIMATE_WINDOW,
                         **gti_kw) -> tuple[pd.DataFrame, pd.Series]:
    """``compute_gti`` continued past the event-level coverage: each month after it (to the last month
    both HDX and EM-DAT cover) gets HDX fatalities x the country's ``hdx_ratios`` and the mean country
    count of the window. Event-level months are untouched (backward rolling, fixed reference)."""
    m = monthly_stable.sort_values(MONTH_COL).reset_index(drop=True)
    end = m[MONTH_COL].max()
    ratio = hdx_ratios(event_pc, hdx_pc, end, window)
    future = hdx_pc[(hdx_pc.index > end) & (hdx_pc.index <= emdat_monthly[MONTH_COL].max())]
    est = pd.DataFrame({MONTH_COL: future.index, "total_fatalities": (future * ratio).sum(axis=1).to_numpy(),
                        "n_countries_covered": int(round(m["n_countries_covered"].tail(window).mean()))})
    g = compute_gti(pd.concat([m, est], ignore_index=True), emdat_monthly, **gti_kw)
    g["estimated"] = g[MONTH_COL] > end
    return g, ratio


def backtest_estimate(monthly_stable: pd.DataFrame, event_pc: pd.DataFrame, hdx_pc: pd.DataFrame,
                      emdat_monthly: pd.DataFrame, *, cutoff, horizon: int = 12,
                      window: int = config.GTI_ESTIMATE_WINDOW, **gti_kw) -> dict:
    """Pretend the event-level data ends at ``cutoff``, estimate the next ``horizon`` months from HDX
    and score them against the event-level index."""
    cutoff = pd.Timestamp(cutoff)
    actual = compute_gti(monthly_stable, emdat_monthly, **gti_kw)
    hdx = hdx_pc[hdx_pc.index <= cutoff + pd.DateOffset(months=horizon)]
    est, _ = compute_gti_extended(monthly_stable[monthly_stable[MONTH_COL] <= cutoff], event_pc, hdx, emdat_monthly, window=window, **gti_kw)
    j = est[est["estimated"]].merge(actual, on=MONTH_COL, suffixes=("_est", "_act"))
    out = {"cutoff": cutoff.strftime("%Y-%m-01"), "months": int(len(j)),
           "first": j[MONTH_COL].min().strftime("%Y-%m-01"), "last": j[MONTH_COL].max().strftime("%Y-%m-01")}
    for col in ("conflict_sub", "gti"):
        err = j[f"{col}_est"] - j[f"{col}_act"]
        out[col] = {"mae": round(float(err.abs().mean()), 2), "max_abs_error": round(float(err.abs().max()), 2),
                    "bias": round(float(err.mean()), 2), "corr": round(float(j[f"{col}_est"].corr(j[f"{col}_act"])), 3)}
    return out


def to_live_rows(g: pd.DataFrame) -> list[dict]:
    rows = []
    for _, r in g.dropna(subset=["gti"]).iterrows():
        row = {"date": pd.Timestamp(r[MONTH_COL]).strftime("%Y-%m-%d"), "gti": round(float(r["gti"]), 2),
               "conflict_sub": round(float(r["conflict_sub"]), 2), "climate_sub": round(float(r["climate_sub"]), 2)}
        if "n_countries" in g.columns and not pd.isna(r.get("n_countries", np.nan)):
            row["n_countries"] = int(r["n_countries"])
        if r.get("estimated", False):
            row.update(estimated=True, source=ESTIMATE_SOURCE)
        rows.append(row)
    return rows


def trend_diagnostics(g: pd.DataFrame) -> dict:
    t = np.arange(len(g), dtype=float)

    def corr(c):
        v = g[c].values.astype(float)
        return float(np.corrcoef(v, t)[0, 1]) if np.std(v) > 0 else float("nan")

    share = float((config.GTI_W_CONFLICT ** 2 * g["conflict_sub"].var()) / g["gti"].var()) if g["gti"].var() > 0 else float("nan")
    return {"method": str(g["method"].iloc[0]) if len(g) else None,
            "corr_time_gti": corr("gti"), "corr_time_conflict": corr("conflict_sub"),
            "corr_time_climate": corr("climate_sub"), "conflict_share_of_variance": share,
            "n_months": int(len(g)), "latest": to_live_rows(g.tail(1))[0] if len(g) else None}
