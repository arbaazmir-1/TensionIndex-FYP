"""EU gas storage (GIE AGSI) from the local cache; network fetch only on request."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from ..timeindex import MONTH_COL, month_start

GIE_COUNTRIES = ("de", "fr", "nl")


def fetch_gie_monthly_storage(countries=GIE_COUNTRIES, start_year=2011, end_year=2026,
                              api_key: str | None = None) -> pd.DataFrame:
    """Monthly average storage fullness (%) per month across ``countries`` from the GIE AGSI API."""
    import requests  # local import: never needed in tests

    key = api_key or os.environ.get("GIE_API_KEY", "")
    if not key:
        raise RuntimeError("GIE_API_KEY not set")
    session = requests.Session()
    session.headers.update({"x-key": key, "Accept": "application/json"})
    vals: dict[pd.Timestamp, list[float]] = {}
    for country in countries:
        for year in range(start_year, end_year + 1):
            try:
                resp = session.get("https://agsi.gie.eu/api",
                                   params={"country": country, "size": 400,
                                           "from": f"{year}-01-01", "to": f"{year}-12-31"}, timeout=25)
                for rec in resp.json().get("data", []):
                    try:
                        v = float(str(rec.get("full", "")).replace("%", ""))
                        gd = rec.get("gasDayStart", "")
                        if gd:
                            vals.setdefault(month_start(pd.Timestamp(gd)), []).append(v)
                    except Exception:
                        pass
            except Exception:
                pass
            time.sleep(0.15)
    rows = [{MONTH_COL: m, "eu_gas_storage_full": float(np.mean(v))} for m, v in sorted(vals.items())]
    return pd.DataFrame(rows, columns=[MONTH_COL, "eu_gas_storage_full"])


def load_eu_storage(cache: Path = config.GIE_CACHE_FILE, *, refresh: bool = False) -> pd.DataFrame:
    """``month, eu_gas_storage_full`` from the cache (default) or a fresh fetch (``refresh=True``)."""
    if refresh or not Path(cache).exists():
        df = fetch_gie_monthly_storage()
        if not df.empty:
            save = df.copy()
            save["year_month"] = save[MONTH_COL].dt.strftime("%Y-%m")
            save[["year_month", "eu_gas_storage_full"]].to_csv(cache, index=False)
        return df
    df = pd.read_csv(cache)
    df[MONTH_COL] = month_start(df["year_month"])
    return df[[MONTH_COL, "eu_gas_storage_full"]].sort_values(MONTH_COL).reset_index(drop=True)
