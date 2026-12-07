"""USDA wheat supply tables -> monthly frame with a one-marketing-year lag."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import config
from ..timeindex import MONTH_COL


def load_usda_wheat_annual(path: Path = config.USDA_WHEAT_FILE) -> pd.DataFrame:
    t1 = pd.read_excel(path, sheet_name="Table01", header=None).iloc[1:].copy()
    t1.columns = ["class", "mkt_yr", "planted_m", "harv_m", "prod_mbu", "yield_ba", "farm_px"]
    t1["class"] = t1["class"].ffill()
    t1 = t1[t1["class"] == "All wheat"].copy()
    t1 = t1[t1["mkt_yr"].astype(str).str.contains("/", na=False)].copy()
    t1["start_yr"] = pd.to_numeric(t1["mkt_yr"].astype(str).str[:4], errors="coerce")
    t1 = t1[t1["start_yr"].between(2000, 2026)].copy()
    for col in ("prod_mbu", "yield_ba", "planted_m"):
        t1[col] = pd.to_numeric(t1[col], errors="coerce")

    t3 = pd.read_excel(path, sheet_name="Table03", header=None).iloc[1:].copy()
    t3.columns = ["mkt_yr", "area_mha", "yield_mt", "prod_mmt", "feed_mmt",
                  "domestic_mmt", "exports_mmt", "ending_stocks_mmt"]
    t3 = t3[t3["mkt_yr"].astype(str).str.contains("/", na=False)].copy()
    t3["start_yr"] = pd.to_numeric(t3["mkt_yr"].astype(str).str[:4], errors="coerce")
    t3 = t3[t3["start_yr"].between(2000, 2026)].copy()
    for col in ("ending_stocks_mmt", "domestic_mmt", "prod_mmt"):
        t3[col] = pd.to_numeric(t3[col], errors="coerce")
    t3["world_stu"] = t3["ending_stocks_mmt"] / (t3["domestic_mmt"] + 1e-8)

    annual = t3[["start_yr", "world_stu", "ending_stocks_mmt"]].merge(
        t1[["start_yr", "prod_mbu", "yield_ba", "planted_m"]], on="start_yr", how="left")
    return annual.sort_values("start_yr").reset_index(drop=True)


def expand_marketing_years(annual: pd.DataFrame) -> pd.DataFrame:
    """Months Jun(sy)..May(sy+1) receive the PRIOR marketing year's finalised values."""
    rows = []
    for _, row in annual.iterrows():
        prior = annual[annual["start_yr"] == row["start_yr"] - 1]
        if prior.empty:
            continue
        prior = prior.iloc[0]
        sy = int(row["start_yr"])
        months = [(sy, m) for m in range(6, 13)] + [(sy + 1, m) for m in range(1, 6)]
        for yr, mo in months:
            rows.append({
                MONTH_COL: pd.Timestamp(year=yr, month=mo, day=1),
                "world_wheat_stu": prior["world_stu"],
                "world_wheat_stocks": prior["ending_stocks_mmt"],
                "us_wheat_prod": prior["prod_mbu"],
                "us_wheat_yield": prior["yield_ba"],
                "us_wheat_planted": prior["planted_m"],
            })
    out = pd.DataFrame(rows).sort_values(MONTH_COL).reset_index(drop=True)
    mo = out[MONTH_COL].dt.month
    out["is_harvest_q"] = mo.isin([8, 9, 10]).astype(float)
    out["is_plant_q"] = mo.isin([3, 4, 5]).astype(float)
    out["world_wheat_stu_yoy"] = out["world_wheat_stu"].diff(12)
    out["us_wheat_prod_yoy"] = out["us_wheat_prod"].diff(12)
    return out


def load_wheat_extra(path: Path = config.USDA_WHEAT_FILE) -> pd.DataFrame:
    return expand_marketing_years(load_usda_wheat_annual(path))
