"""Country-level GPR and commodity disaster-exposure feature blocks."""
import numpy as np
import pandas as pd
import pytest

from tensionindex import config
from tensionindex.data.acled import monthly_acled
from tensionindex.data.emdat import monthly_emdat, monthly_emdat_by_group
from tensionindex.data.merge import assemble_commodity_frame, build_base_frame, make_df_clean
from tensionindex.features.columns import EXTENDED_STEMS, passthrough_columns
from tensionindex.features.exog_features import (disaster_group_feature_frame, exog_feature_frame,
                                                 gprc_feature_frame, gprc_selection)

GPRC_ISO = ("SAU", "RUS", "ISR", "UKR", "NOR", "EGY", "VEN", "USA")
DIS_TYPES = ("Drought", "Flood", "Extreme temperature", "Storm", "Earthquake")
DIS_ISO = ("USA", "RUS", "UKR", "DEU", "SAU", "IRQ", "NOR", "BRA")


# Every fixture below draws from a generator local to this module: the session ``rng``
# fixture is one shared stream, so consuming it here would change other modules' fixtures.
@pytest.fixture(scope="module")
def gprc(months):
    """Synthetic GPRC panel: one strictly positive index per ISO3, month-indexed."""
    gen = np.random.default_rng(21)
    n = len(months)
    data = {iso: pd.Series(np.abs(1.0 + np.cumsum(gen.normal(0, 0.05, n))) + 0.1, index=months)
            for iso in GPRC_ISO}
    f = pd.DataFrame(data)
    f.index.name = "month"
    return f


@pytest.fixture(scope="module")
def gpr_global(months):
    gen = np.random.default_rng(22)
    return pd.Series(100 + np.abs(np.cumsum(gen.normal(0, 3, len(months)))), index=months, name="GPR")


@pytest.fixture(scope="module")
def emdat_group_rows(months):
    gen = np.random.default_rng(23)
    rows = []
    for m in months:
        for _ in range(int(gen.poisson(3))):
            rows.append({"Start Year": m.year, "Start Month": m.month,
                         "ISO": DIS_ISO[int(gen.integers(0, len(DIS_ISO)))],
                         "Disaster Type": DIS_TYPES[int(gen.integers(0, len(DIS_TYPES)))],
                         "Total Deaths": float(gen.exponential(20)),
                         "Total Affected": float(gen.exponential(5000))})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def acled_monthly(months):
    """Monthly ACLED aggregates from synthetic events (local generator)."""
    gen = np.random.default_rng(24)
    types = ["Protests", "Riots", "Battles", "Violence against civilians",
             "Explosions/Remote violence", "Strategic developments"]
    rows = []
    for m in months:
        for c in range(6):
            for _ in range(int(gen.poisson(3))):
                rows.append({"event_date": (m + pd.Timedelta(days=int(gen.integers(0, 28)))).strftime("%Y-%m-%d"),
                             "country": f"S{c}", "fatalities": int(gen.poisson(1.5)),
                             "event_type": types[int(gen.integers(0, len(types)))]})
    return monthly_acled(pd.DataFrame(rows))


@pytest.fixture(scope="module")
def emdat_monthly(months):
    gen = np.random.default_rng(25)
    rows = [{"Start Year": m.year, "Start Month": m.month,
             "Total Deaths": float(gen.exponential(50)), "Total Affected": float(gen.exponential(20000))}
            for m in months for _ in range(int(gen.poisson(1.2)))]
    return monthly_emdat(pd.DataFrame(rows))


@pytest.fixture(scope="module")
def gepu(months):
    gen = np.random.default_rng(26)
    s = pd.Series(150 + np.cumsum(gen.normal(0, 8, len(months))), index=months)
    s.iloc[:24] = np.nan                       # leading gap, as in the real series
    return s


@pytest.fixture(scope="module")
def emdat_groups(emdat_group_rows):
    return monthly_emdat_by_group(emdat_group_rows, config.DISASTER_EXPOSURE_GROUPS)


# ---------------------------------------------------------------------------
# country-level GPR
# ---------------------------------------------------------------------------
def test_gprc_selection_falls_back_when_a_country_is_absent():
    countries, groups = gprc_selection(GPRC_ISO)
    assert "IRN" not in countries and "ISR" in countries          # Iran absent -> Israel stands in
    assert countries[:2] == ["SAU", "RUS"]
    assert set(countries) == {"SAU", "RUS", "ISR", "UKR", "NOR"}
    assert groups["blacksea"] == ["RUS", "UKR"]
    assert set(groups["gulf"]) == {"SAU", "EGY", "ISR", "VEN"}    # only the members the export carries


def test_gprc_selection_prefers_the_real_country_over_the_fallback():
    countries, _ = gprc_selection(GPRC_ISO + ("IRN",))
    assert "IRN" in countries
    assert countries.count("ISR") == 0                            # no fallback needed


def test_gprc_selection_drops_empty_groups():
    _, groups = gprc_selection(("RUS", "UKR"))
    assert set(groups) == {"blacksea"}


def test_gprc_block_columns_and_lags(gprc, gpr_global):
    f = gprc_feature_frame(gprc, gpr_global)
    for iso in ("sau", "rus", "isr", "ukr", "nor"):
        for suffix in ("lag1", "lag2", "roll3m", "zscore", "spike"):
            assert f"gprc_{iso}_{suffix}" in f.columns
    for grp in ("gulf", "blacksea"):
        assert {f"gprc_{grp}_lag1", f"gprc_{grp}_spike"} <= set(f.columns)
    assert np.allclose(f["gprc_rus_lag1"].dropna().values, gprc["RUS"].shift(1).dropna().values)
    assert np.allclose(f["gprc_rus_lag2"].dropna().values, gprc["RUS"].shift(2).dropna().values)
    assert np.allclose(f["gprc_blacksea_lag1"].dropna().values,
                       gprc[["RUS", "UKR"]].mean(axis=1).shift(1).dropna().values)
    assert f["gprc_gulf_spike"].dropna().isin([0.0, 1.0]).all()


def test_gprc_share_is_the_lagged_ratio_to_the_global_index(gprc, gpr_global):
    f = gprc_feature_frame(gprc, gpr_global)
    share = (gprc["SAU"] / gpr_global).shift(1)
    assert np.allclose(f["gprc_share_sau_lag1"].dropna().values, share.dropna().values)
    assert "gprc_share_sau_spike" not in f.columns                # shares carry no spike flag
    assert {"gprc_share_gulf_lag1", "gprc_share_blacksea_zscore"} <= set(f.columns)


def test_gprc_share_block_is_skipped_without_a_global_index(gprc):
    f = gprc_feature_frame(gprc, None)
    assert not [c for c in f.columns if c.startswith("gprc_share_")]


def test_gprc_share_survives_a_zero_global_index(gprc, gpr_global):
    g = gpr_global.copy()
    g.iloc[50] = 0.0
    f = gprc_feature_frame(gprc, g)
    assert not np.isinf(f["gprc_share_sau_lag1"].astype(float)).any()


# ---------------------------------------------------------------------------
# disaster exposure
# ---------------------------------------------------------------------------
def test_disaster_block_columns(emdat_groups):
    f = disaster_group_feature_frame(emdat_groups)
    for prefix in ("dis_wheat_", "dis_oil_", "dis_gas_"):
        for measure in ("count", "deaths_log", "affected_log"):
            for suffix in ("lag1", "lag2", "roll3m", "zscore", "spike", "roll12m_sum"):
                assert f"{prefix}{measure}_{suffix}" in f.columns
    assert len(f.columns) == 3 * 3 * 6


def test_disaster_block_lags_and_rolling_sum(emdat_groups):
    f = disaster_group_feature_frame(emdat_groups)
    cnt = emdat_groups["wheat_exporters_disaster_count"].astype(float)
    assert np.allclose(f["dis_wheat_count_lag1"].dropna().values, cnt.shift(1).dropna().values)
    assert np.allclose(f["dis_wheat_count_roll12m_sum"].dropna().values,
                       cnt.shift(1).rolling(12, min_periods=1).sum().dropna().values)
    aff = np.log1p(emdat_groups["gas_europe_total_affected"].astype(float))
    assert np.allclose(f["dis_gas_affected_log_lag2"].dropna().values, aff.shift(2).dropna().values)


def test_disaster_block_is_not_min_max_scaled(emdat_groups):
    """The levels stay raw counts, so nothing is bounded to 0-100 by the full sample."""
    f = disaster_group_feature_frame(emdat_groups)
    cnt = emdat_groups["oil_gulf_disaster_count"].astype(float)
    assert f["dis_oil_count_lag1"].max() == cnt[:-1].max()
    # doubling one month's count later in the sample leaves earlier features untouched
    bumped = emdat_groups.copy()
    bumped.iloc[-1, bumped.columns.get_loc("oil_gulf_disaster_count")] += 500
    g = disaster_group_feature_frame(bumped)
    assert np.allclose(f["dis_oil_count_lag1"].iloc[:-1].fillna(0), g["dis_oil_count_lag1"].iloc[:-1].fillna(0))


def test_disaster_block_missing_group_is_skipped(emdat_groups):
    f = disaster_group_feature_frame(emdat_groups[["wheat_exporters_disaster_count",
                                                   "wheat_exporters_total_deaths",
                                                   "wheat_exporters_total_affected"]])
    assert all(c.startswith("dis_wheat_") for c in f.columns) and len(f.columns) == 18


# ---------------------------------------------------------------------------
# the blocks join the main feature set whenever their inputs are present
# ---------------------------------------------------------------------------
def _raw(gprc, gpr_global, emdat_groups, gepu, with_blocks=True):
    raw = {"gpr": pd.DataFrame({"GPR": gpr_global, "GPRT": gpr_global, "GPRA": gpr_global}), "gepu": gepu}
    if with_blocks:
        raw |= {"gpr_countries": gprc, "emdat_groups": emdat_groups}
    return raw


def test_exog_frame_adds_the_blocks(gprc, gpr_global, emdat_groups, gepu):
    off = exog_feature_frame(_raw(gprc, gpr_global, emdat_groups, gepu, with_blocks=False))
    on = exog_feature_frame(_raw(gprc, gpr_global, emdat_groups, gepu))
    assert not [c for c in off.columns if c.startswith(EXTENDED_STEMS)]
    added = [c for c in on.columns if c.startswith(EXTENDED_STEMS)]
    assert len(added) == len(on.columns) - len(off.columns) == 63 + 54
    assert list(off.columns) == [c for c in on.columns if not c.startswith(EXTENDED_STEMS)]


@pytest.fixture(scope="module")
def frames(acled_monthly, emdat_monthly, gepu, gprc, gpr_global, emdat_groups, months):
    """(base_clean, feature list) without and with the country-level blocks on the same inputs."""
    gen = np.random.default_rng(27)
    price = pd.Series(50 * np.exp(np.cumsum(gen.normal(0, .06, len(months)))), index=months, name="price")
    price.index.name = "month"
    out = {}
    for with_blocks in (False, True):
        df, _ = build_base_frame(price, acled_monthly, emdat_monthly,
                                 _raw(gprc, gpr_global, emdat_groups, gepu, with_blocks))
        out[with_blocks] = make_df_clean(df)
    return out


def test_base_frame_gains_exactly_the_new_columns(frames):
    (_, off), (_, on) = frames[False], frames[True]
    new = [c for c in on if c.startswith(EXTENDED_STEMS)]
    assert len(new) == 117 and len(on) == len(off) + 117
    assert [c for c in off if c.startswith(EXTENDED_STEMS)] == []


def test_extended_features_have_no_nan_or_inf_after_fill(frames):
    clean, feats = frames[True]
    new = clean[[c for c in feats if c.startswith(EXTENDED_STEMS)]].astype(float)
    assert not new.isna().any().any()
    assert np.isfinite(new.values).all()
    assert not [c for c in new.columns if new[c].std() == 0]       # nothing degenerate


def test_commodity_frames_inherit_the_blocks(frames, months):
    gen = np.random.default_rng(28)
    pink = pd.DataFrame({"month": months,
                         "wheat": 200 * np.exp(np.cumsum(gen.normal(0, .04, len(months)))),
                         "natgas": 8 * np.exp(np.cumsum(gen.normal(0, .08, len(months))))})
    for key in ("wheat", "natgas"):
        spec = config.COMMODITIES[key]
        _, off_cols, _ = assemble_commodity_frame(spec, pink, frames[False][0], None)
        frame, on_cols, _ = assemble_commodity_frame(spec, pink, frames[True][0], None)
        assert [c for c in off_cols if c.startswith(EXTENDED_STEMS)] == []
        assert len([c for c in on_cols if c.startswith(EXTENDED_STEMS)]) == 117
        assert len(on_cols) == len(off_cols) + 117
        assert np.isfinite(frame[on_cols].astype(float).values).all()


def test_passthrough_includes_the_blocks(frames):
    clean, _ = frames[True]
    assert len([c for c in passthrough_columns(clean) if c.startswith(EXTENDED_STEMS)]) == 117
