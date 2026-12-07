"""EM-DAT exposure groups: monthly_emdat_by_group and the unchanged monthly_emdat."""
import numpy as np
import pandas as pd
import pytest

from tensionindex import config
from tensionindex.data.emdat import monthly_emdat, monthly_emdat_by_group

TYPES = ("Drought", "Flood", "Extreme temperature", "Storm", "Earthquake", "Epidemic")
ISOS = ("USA", "RUS", "UKR", "DEU", "SAU", "IRQ", "BRA")
GROUPS = {
    "wheat_exporters": {"iso": ("USA", "RUS", "UKR"), "types": ("Drought", "Flood")},
    "oil_gulf": {"iso": ("SAU", "IRQ"), "types": ("Storm", "Flood", "Earthquake")},
}


@pytest.fixture(scope="module")
def emdat_group_rows(months):
    """Synthetic EM-DAT rows carrying the ISO and Disaster Type columns the groups filter on.

    Drawn from a generator local to this module: the session ``rng`` fixture is a single
    shared stream, so consuming it here would change every other module's fixtures.
    """
    gen = np.random.default_rng(11)
    rows = []
    for m in months:
        for _ in range(int(gen.poisson(3))):
            rows.append({
                "Start Year": m.year, "Start Month": m.month,
                "ISO": ISOS[int(gen.integers(0, len(ISOS)))],
                "Country": "Somewhere",
                "Disaster Type": TYPES[int(gen.integers(0, len(TYPES)))],
                "Total Deaths": float(gen.exponential(20)),
                "Total Affected": float(gen.exponential(5000)),
            })
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def plain_emdat_rows(months):
    """The minimal EM-DAT shape (no ISO or type columns) that ``monthly_emdat`` sees."""
    gen = np.random.default_rng(12)
    rows = [{"Start Year": m.year, "Start Month": m.month,
             "Total Deaths": float(gen.exponential(50)), "Total Affected": float(gen.exponential(20000))}
            for m in months for _ in range(int(gen.poisson(1.2)))]
    return pd.DataFrame(rows)


def test_group_columns_and_monthly_index(emdat_group_rows, months):
    g = monthly_emdat_by_group(emdat_group_rows, GROUPS)
    assert list(g.columns) == [f"{name}_{m}" for name in GROUPS
                               for m in ("disaster_count", "total_deaths", "total_affected")]
    assert g.index.name == "month"
    assert (g.index == pd.date_range(months.min(), months.max(), freq="MS")).all()   # gap-free
    assert not g.isna().any().any()
    assert (g >= 0).all().all()


def test_group_counts_match_a_manual_filter(emdat_group_rows):
    g = monthly_emdat_by_group(emdat_group_rows, GROUPS)
    w = emdat_group_rows.copy()
    w["month"] = pd.to_datetime(dict(year=w["Start Year"], month=w["Start Month"], day=1))
    sel = w[w["ISO"].isin(GROUPS["wheat_exporters"]["iso"]) & w["Disaster Type"].isin(GROUPS["wheat_exporters"]["types"])]
    expected = sel.groupby("month").size().reindex(g.index).fillna(0)
    assert np.allclose(g["wheat_exporters_disaster_count"].values, expected.values)
    assert np.isclose(g["wheat_exporters_total_deaths"].sum(), sel["Total Deaths"].sum())
    # the group is a strict subset of every disaster in the file
    assert g["wheat_exporters_disaster_count"].sum() < len(w)


def test_disjoint_groups_do_not_share_rows(emdat_group_rows):
    g = monthly_emdat_by_group(emdat_group_rows, GROUPS)
    total = monthly_emdat(emdat_group_rows)["disaster_count"].sum()
    assert g["wheat_exporters_disaster_count"].sum() + g["oil_gulf_disaster_count"].sum() <= total


def test_empty_months_are_zero_not_missing(months):
    rows = pd.DataFrame([
        {"Start Year": 2010, "Start Month": 3, "ISO": "USA", "Country": "United States",
         "Disaster Type": "Drought", "Total Deaths": 2.0, "Total Affected": 100.0},
        {"Start Year": 2010, "Start Month": 7, "ISO": "SAU", "Country": "Saudi Arabia",
         "Disaster Type": "Storm", "Total Deaths": 1.0, "Total Affected": 10.0},
    ])
    g = monthly_emdat_by_group(rows, GROUPS)
    assert len(g) == 5                                            # 2010-03 .. 2010-07
    assert g.loc["2010-04-01", "wheat_exporters_disaster_count"] == 0.0
    assert g.loc["2010-03-01", "wheat_exporters_disaster_count"] == 1.0
    assert g.loc["2010-07-01", "oil_gulf_disaster_count"] == 1.0
    assert g.loc["2010-03-01", "oil_gulf_disaster_count"] == 0.0


def test_unknown_iso_or_type_yields_an_all_zero_group(emdat_group_rows):
    g = monthly_emdat_by_group(emdat_group_rows, {"nowhere": {"iso": ("ZZZ",), "types": ("Flood",)}})
    assert (g["nowhere_disaster_count"] == 0).all()


def test_case_insensitive_type_matching(emdat_group_rows):
    a = monthly_emdat_by_group(emdat_group_rows, {"g": {"iso": ("USA",), "types": ("Flood",)}})
    b = monthly_emdat_by_group(emdat_group_rows, {"g": {"iso": ("usa",), "types": ("flood",)}})
    assert np.allclose(a["g_disaster_count"].values, b["g_disaster_count"].values)


def test_monthly_emdat_is_unchanged_by_the_shared_month_helper(plain_emdat_rows):
    m = monthly_emdat(plain_emdat_rows)
    w = plain_emdat_rows.copy()
    w["month"] = pd.to_datetime(dict(year=w["Start Year"], month=w["Start Month"], day=1))
    exp = w.groupby("month").agg(disaster_count=("month", "count"), total_deaths=("Total Deaths", "sum"),
                                 total_affected=("Total Affected", "sum")).reset_index()
    pd.testing.assert_frame_equal(m, exp.sort_values("month").reset_index(drop=True))


def test_configured_groups_are_well_formed():
    assert set(config.DISASTER_EXPOSURE_GROUPS) == set(config.DISASTER_GROUP_PREFIX)
    for name, spec in config.DISASTER_EXPOSURE_GROUPS.items():
        assert spec["iso"] and spec["types"], name
        assert all(len(c) == 3 and c.isupper() for c in spec["iso"]), name
