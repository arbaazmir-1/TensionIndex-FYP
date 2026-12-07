"""Shared synthetic fixtures. No raw data is read here; realdata tests skip themselves."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tensionindex import config as ti_config


def pytest_collection_modifyitems(config, items):
    have_raw = ti_config.DATA_RAW.exists() and any(ti_config.DATA_RAW.glob("acled_*.csv"))
    skip = pytest.mark.skip(reason="needs data/raw")
    for item in items:
        if "realdata" in item.keywords and not have_raw:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(0)


@pytest.fixture(scope="session")
def months():
    return pd.date_range("2003-01-01", "2024-12-01", freq="MS")


@pytest.fixture(scope="session")
def rw_prices(months, rng):
    # additive random walk (constant step scale) so the in-sample naive MAE is a valid MASE scale
    steps = rng.normal(0, 4.0, len(months))
    return pd.Series(np.clip(200 + np.cumsum(steps), 20, None), index=months, name="price")


@pytest.fixture(scope="session")
def ar_prices(months, rng):
    """Log-price with AR(1) increments (phi=0.6): a series where ARIMA(1,1,0) beats naive."""
    n = len(months)
    d = np.zeros(n)
    eps = rng.normal(0, 0.05, n)
    for t in range(1, n):
        d[t] = 0.6 * d[t - 1] + eps[t]
    return pd.Series(40 * np.exp(np.cumsum(d)), index=months, name="price")


@pytest.fixture(scope="session")
def acled_events(months, rng):
    """Synthetic ACLED rows whose country coverage grows over time."""
    types = ["Protests", "Riots", "Battles", "Violence against civilians",
             "Explosions/Remote violence", "Strategic developments"]
    stable = [f"S{i}" for i in range(6)]
    rows = []
    for m in months:
        countries = list(stable)
        if m.year >= 2012:
            countries += [f"N{i}" for i in range(4)]
        if m.year >= 2018:
            countries += [f"L{i}" for i in range(10)]
        for c in countries:
            k = rng.poisson(3)
            for _ in range(k):
                rows.append({
                    "event_date": (m + pd.Timedelta(days=int(rng.integers(0, 28)))).strftime("%Y-%m-%d"),
                    "country": c,
                    "fatalities": int(rng.poisson(1.5)),
                    "event_type": types[int(rng.integers(0, len(types)))],
                })
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def emdat_rows(months, rng):
    rows = []
    for m in months:
        for _ in range(int(rng.poisson(1.2))):
            rows.append({
                "Start Year": m.year, "Start Month": m.month,
                "Total Deaths": float(rng.exponential(50)),
                "Total Affected": float(rng.exponential(20000)),
            })
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def exog_raw(months, rng):
    """Raw exogenous level series with leading NaNs, indexed by month."""
    n = len(months)
    lvl = lambda base, sd: pd.Series(base + np.cumsum(rng.normal(0, sd, n)), index=months)
    out = {
        "GPR": lvl(100, 5), "GPRT": lvl(100, 5), "GPRA": lvl(100, 5),
        "GEPU": lvl(150, 8), "VIX": lvl(20, 1).clip(lower=9),
        "inventories": lvl(400_000, 3000), "ENSO_SST": pd.Series(26.5 + np.sin(np.arange(n) * 2 * np.pi / 12) + rng.normal(0, .3, n), index=months),
        "FAO_FPI": lvl(100, 2), "FAO_CEREALS": lvl(100, 2.5),
    }
    out["GEPU"].iloc[:24] = np.nan
    return out
