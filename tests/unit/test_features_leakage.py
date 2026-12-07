"""No feature at month t may depend on any input at month t (or later)."""
import numpy as np
import pandas as pd
import pytest

from tensionindex import config
from tensionindex.data.acled import monthly_acled
from tensionindex.data.emdat import monthly_emdat
from tensionindex.data.merge import build_base_frame, make_df_clean
from tensionindex.features.columns import CONTEMPORANEOUS_EXCL
from tensionindex.features.exog_features import exog_feature_frame
from tensionindex.features.price import commodity_price_block
from tensionindex.labels import make_targets


@pytest.fixture(scope="module")
def base_inputs(acled_events, emdat_rows, exog_raw, months, rng):
    price = pd.Series(50 * np.exp(np.cumsum(rng.normal(0, .06, len(months)))), index=months, name="price")
    price.index.name = "month"
    raw = {"gpr": pd.DataFrame({"GPR": exog_raw["GPR"], "GPRT": exog_raw["GPRT"], "GPRA": exog_raw["GPRA"]}),
           "gepu": exog_raw["GEPU"], "inventories": exog_raw["inventories"], "enso": exog_raw["ENSO_SST"],
           "fao": pd.DataFrame({"fpi": exog_raw["FAO_FPI"], "cereals": exog_raw["FAO_CEREALS"]}), "vix": exog_raw["VIX"]}
    return price, monthly_acled(acled_events), monthly_emdat(emdat_rows), raw


def test_base_frame_features_do_not_use_month_t(base_inputs):
    price, acled_m, emdat_m, raw = base_inputs
    df, _ = build_base_frame(price, acled_m, emdat_m, raw)
    clean, feats = make_df_clean(df)
    t = 150
    month_t = clean.loc[t, "month"]
    # perturb every raw input at month t only
    price2 = price.copy(); price2.loc[month_t] *= 1.5
    acled2 = acled_m.copy(); acled2.loc[acled2.month == month_t, ["total_events", "total_fatalities", "battle_count"]] *= 5
    emdat2 = emdat_m.copy(); emdat2.loc[emdat2.month == month_t, ["total_deaths", "total_affected"]] *= 5
    raw2 = {k: (v.copy()) for k, v in raw.items()}
    raw2["gepu"].loc[month_t] *= 3
    raw2["gpr"].loc[month_t, "GPR"] *= 3
    df2, _ = build_base_frame(price2, acled2, emdat2, raw2)
    clean2, _ = make_df_clean(df2)
    a, b = clean.set_index("month"), clean2.set_index("month")
    # the min-max conflict/disaster scores are scaled over a reference window, so features built on
    # them are covered by test_no_lookahead.py; test only features not built on those scores
    scored = [c for c in feats if "conflict_intensity_score" in c or "disaster_severity_score" in c
              or c in ("gpr_x_conflict",)]
    testable = [c for c in feats if c not in scored]
    changed_at_t = [c for c in testable if not np.isclose(a.loc[month_t, c], b.loc[month_t, c], equal_nan=True)]
    assert changed_at_t == [], f"features at month t changed when inputs at t changed: {changed_at_t}"
    # and something DID change at t+1 (the perturbation propagated with a lag)
    nxt = a.index[a.index.get_loc(month_t) + 1]
    assert any(not np.isclose(a.loc[nxt, c], b.loc[nxt, c], equal_nan=True) for c in testable)


def test_contemporaneous_columns_excluded(base_inputs):
    price, acled_m, emdat_m, raw = base_inputs
    df, _ = build_base_frame(price, acled_m, emdat_m, raw)
    _, feats = make_df_clean(df)
    assert not (set(feats) & CONTEMPORANEOUS_EXCL)
    assert "price" not in feats and "monthly_return" not in feats and not any(f.startswith("rig_") for f in feats)


def test_commodity_price_block_is_lagged(months, rng):
    price = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, .05, len(months)))), index=months)
    pm = commodity_price_block(price, seasonal=True, month=pd.Series(months))
    t = 100
    price2 = price.copy(); price2.iloc[t] *= 1.3
    pm2 = commodity_price_block(price2, seasonal=True, month=pd.Series(months))
    feats = [c for c in pm.columns if c not in ("price", "monthly_return")]
    changed = [c for c in feats if not np.isclose(pm[c].iloc[t], pm2[c].iloc[t], equal_nan=True)]
    assert changed == []


def test_targets_use_training_quantile_only(months, rng):
    r = pd.Series(rng.normal(0, .05, len(months)), index=months)
    spec = config.COMMODITIES["brent"]
    t1, thr1 = make_targets(r, pd.Series(months), spec)
    r2 = r.copy(); r2[months > config.TRAIN_END] = 5.0     # absurd test-period returns
    t2, thr2 = make_targets(r2, pd.Series(months), spec)
    assert thr1["target_C"] == thr2["target_C"]
    assert thr1["target_A"] == 0.10 and thr1["target_B"] == 0.075


def test_exog_frame_shifts(exog_raw):
    raw = {"gepu": exog_raw["GEPU"], "vix": exog_raw["VIX"]}
    f = exog_feature_frame(raw)
    g = exog_raw["GEPU"]
    assert np.allclose(f["gepu_lag1"].dropna().values, g.shift(1).dropna().values)
    assert f["vix_spike"].isin([0.0, 1.0]).all()


# ---------------------------------------------------------------------------
# extended blocks (country GPR, commodity disaster exposure)
# ---------------------------------------------------------------------------
GPRC_ISO = ("SAU", "RUS", "ISR", "UKR", "NOR", "EGY", "VEN")
DIS_TYPES = ("Drought", "Flood", "Extreme temperature", "Storm", "Earthquake")
DIS_ISO = ("USA", "RUS", "UKR", "DEU", "SAU", "IRQ", "NOR")


@pytest.fixture(scope="module")
def extended_inputs(base_inputs, months):
    """base_inputs plus the two extended raw sources (GPRC panel, EM-DAT group panel).

    The extra inputs come from a generator local to this module: the session ``rng``
    fixture is one shared stream and drawing from it here would change other modules.
    """
    from tensionindex.data.emdat import monthly_emdat_by_group

    price, acled_m, emdat_m, raw = base_inputs
    gen = np.random.default_rng(31)
    n = len(months)
    gprc = pd.DataFrame({iso: np.abs(1.0 + np.cumsum(gen.normal(0, .05, n))) + 0.1 for iso in GPRC_ISO},
                        index=months)
    gprc.index.name = "month"
    rows = []
    for m in months:
        for _ in range(int(gen.poisson(3))):
            rows.append({"Start Year": m.year, "Start Month": m.month,
                         "ISO": DIS_ISO[int(gen.integers(0, len(DIS_ISO)))],
                         "Disaster Type": DIS_TYPES[int(gen.integers(0, len(DIS_TYPES)))],
                         "Total Deaths": float(gen.exponential(20)),
                         "Total Affected": float(gen.exponential(5000))})
    groups = monthly_emdat_by_group(pd.DataFrame(rows), config.DISASTER_EXPOSURE_GROUPS)
    raw = {**raw, "gpr_countries": gprc, "emdat_groups": groups}
    return price, acled_m, emdat_m, raw


def test_extended_features_do_not_use_month_t(extended_inputs):
    price, acled_m, emdat_m, raw = extended_inputs
    df, _ = build_base_frame(price, acled_m, emdat_m, raw)
    clean, feats = make_df_clean(df)
    t = 150
    month_t = clean.loc[t, "month"]

    raw2 = {k: v.copy() for k, v in raw.items()}
    raw2["gpr"].loc[month_t, "GPR"] *= 3                       # moves both gpr_ and gprc_share_
    raw2["gpr_countries"].loc[month_t, :] *= 5
    raw2["emdat_groups"].loc[month_t, :] *= 7
    df2, _ = build_base_frame(price, acled_m, emdat_m, raw2)
    clean2, _ = make_df_clean(df2)

    a, b = clean.set_index("month"), clean2.set_index("month")
    new = [c for c in feats if c.startswith(("gprc_", "dis_"))]
    assert len(new) == 117
    changed_at_t = [c for c in new if not np.isclose(a.loc[month_t, c], b.loc[month_t, c], equal_nan=True)]
    assert changed_at_t == [], f"extended features at month t changed when inputs at t changed: {changed_at_t}"
    nxt = a.index[a.index.get_loc(month_t) + 1]
    changed_at_t1 = [c for c in new if not np.isclose(a.loc[nxt, c], b.loc[nxt, c], equal_nan=True)]
    assert changed_at_t1, "the perturbation never propagated to month t+1"
    assert any(c.startswith("gprc_") for c in changed_at_t1) and any(c.startswith("dis_") for c in changed_at_t1)


def test_extended_features_ignore_the_whole_future(extended_inputs):
    """Everything after month t may change without moving a single feature at t."""
    price, acled_m, emdat_m, raw = extended_inputs
    df, _ = build_base_frame(price, acled_m, emdat_m, raw)
    clean, feats = make_df_clean(df)
    t = 150
    month_t = clean.loc[t, "month"]

    raw2 = {k: v.copy() for k, v in raw.items()}
    raw2["gpr_countries"].loc[raw2["gpr_countries"].index >= month_t, :] *= 9
    raw2["emdat_groups"].loc[raw2["emdat_groups"].index >= month_t, :] *= 9
    df2, _ = build_base_frame(price, acled_m, emdat_m, raw2)
    clean2, _ = make_df_clean(df2)

    a, b = clean.set_index("month"), clean2.set_index("month")
    new = [c for c in feats if c.startswith(("gprc_", "dis_"))]
    upto_t = a.index[a.index <= month_t]
    changed = [c for c in new if not np.allclose(a.loc[upto_t, c], b.loc[upto_t, c], equal_nan=True)]
    assert changed == [], f"extended features up to month t changed with future inputs: {changed}"
