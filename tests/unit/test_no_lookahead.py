"""Features and evaluation never use information from after the decision month.

Every input after a month t is changed at once and no feature on a row <= t may move (a full-sample
min-max, climatology or same-month Henry Hub level would all fail this), the month-end block uses
only the previous month's closes, and thresholds / out-of-fold scores never see the window being
scored.
"""
import numpy as np
import pandas as pd
import pytest

from tensionindex import config
from tensionindex.classify.oof import pooled_oof_probs
from tensionindex.classify.preprocess import fit_scaler_clip
from tensionindex.classify.rolling_origin import run_rolling_origin
from tensionindex.classify.thresholds import threshold_causal_quantile
from tensionindex.data.acled import monthly_acled
from tensionindex.data.emdat import monthly_emdat
from tensionindex.data.merge import build_base_frame, make_df_clean
from tensionindex.features.extra import natgas_extra_features
from tensionindex.features.price import month_end_block
from tests.unit.test_classify_ablation import BRENT_COLS, synthetic_frame, two_windows


def _daily(start="2014-01-01", end="2017-12-31", seed=3):
    days = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    return pd.Series(60 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days)))), index=days)


def test_month_end_block_uses_only_the_previous_month():
    d = _daily()
    base = month_end_block(d).set_index("month")
    d2 = d.copy()
    d2[(d2.index >= "2016-06-01") & (d2.index < "2016-07-01")] *= 1.3     # move June 2016 only
    pert = month_end_block(d2).set_index("month")
    changed = ~np.isclose(base.values, pert.values, equal_nan=True).all(axis=1)
    # June closes reach the July row first (and August's vol via the first July return), never earlier
    assert base.index[changed].min() == pd.Timestamp("2016-07-01")
    row = base.loc["2016-07-01"]
    june = d[(d.index >= "2016-06-01") & (d.index < "2016-07-01")]
    assert row["me_gap_last"] == pytest.approx(june.iloc[-1] / june.mean() - 1)


def test_month_end_block_partial_month_is_missing_not_stale():
    d = _daily(end="2016-06-08")                                            # June 2016 has 6 closes
    out = month_end_block(d).set_index("month")
    assert np.isnan(out.loc["2016-07-01"]).all() and out.loc["2016-06-01"].notna().all()


@pytest.fixture(scope="module")
def strict_inputs(acled_events, emdat_rows, exog_raw, months, rng):
    price = pd.Series(50 * np.exp(np.cumsum(rng.normal(0, .06, len(months)))), index=months, name="price")
    price.index.name = "month"
    raw = {"gpr": pd.DataFrame({"GPR": exog_raw["GPR"], "GPRT": exog_raw["GPRT"], "GPRA": exog_raw["GPRA"]}),
           "gepu": exog_raw["GEPU"], "inventories": exog_raw["inventories"], "enso": exog_raw["ENSO_SST"],
           "fao": pd.DataFrame({"fpi": exog_raw["FAO_FPI"], "cereals": exog_raw["FAO_CEREALS"]}), "vix": exog_raw["VIX"]}
    return price, monthly_acled(acled_events), monthly_emdat(emdat_rows), raw


def test_strict_base_frame_ignores_the_whole_future(strict_inputs):
    """Every input after month t changes; no feature on a row <= t may move. t is after the
    min-max reference period (HPO_TRAIN_END), as every test month is."""
    price, acled_m, emdat_m, raw = strict_inputs
    me = month_end_block(_daily("2002-11-01", "2024-12-31"))
    df, _ = build_base_frame(price, acled_m, emdat_m, raw, month_end=me)
    clean, feats = make_df_clean(df)
    t = pd.Timestamp("2016-06-01")
    later = lambda idx: pd.DatetimeIndex(idx) > t
    price2 = price.where(~later(price.index), price * 1.7)
    acled2 = acled_m.copy(); num = [c for c in acled2.columns if c != "month"]
    acled2.loc[acled2.month > t, num] = acled2.loc[acled2.month > t, num] * 9 + 50
    emdat2 = emdat_m.copy(); emdat2.loc[emdat2.month > t, ["disaster_count", "total_deaths", "total_affected"]] *= 9
    raw2 = {k: v.copy() for k, v in raw.items()}
    for k in ("gepu", "inventories", "enso", "vix"):
        raw2[k][later(raw2[k].index)] *= 3
    for k in ("gpr", "fao"):
        raw2[k].loc[later(raw2[k].index)] *= 3
    me2 = month_end_block(_daily("2002-11-01", "2024-12-31").pipe(lambda s: s.where(s.index < "2016-07-01", s * 2)))
    df2, _ = build_base_frame(price2, acled2, emdat2, raw2, month_end=me2)
    clean2, _ = make_df_clean(df2)
    a, b = clean.set_index("month"), clean2.set_index("month")
    upto = a.index[a.index <= t]
    changed = [c for c in feats if not np.allclose(a.loc[upto, c], b.loc[upto, c], equal_nan=True)]
    assert changed == [], f"features at rows <= t moved with inputs after t: {changed}"
    assert any(c.startswith("conflict_intensity_score") for c in feats)   # the min-max scores are covered
    assert {"me_gap_last", "enso_lag1", "inventory_seasonal_surprise"} <= set(feats)


def test_strict_base_frame_carries_conflict_forward_past_coverage(strict_inputs):
    price, acled_m, emdat_m, raw = strict_inputs
    cut = acled_m[acled_m.month <= "2023-06-01"]
    df, _ = build_base_frame(price, cut, emdat_m, raw)
    after = df[df.month > "2023-06-01"]
    assert (after["total_events"] == df.loc[df.month == "2023-06-01", "total_events"].iloc[0]).all()


def test_strict_natgas_extras_have_no_same_month_level_or_future_climatology():
    months = pd.date_range("2011-01-01", "2020-12-01", freq="MS")
    rng = np.random.default_rng(1)
    hh = pd.DataFrame({"month": months, "henry_hub_price": 3 + rng.random(len(months))})
    st = pd.DataFrame({"month": months, "eu_gas_storage_full": 50 + 30 * np.sin(np.arange(len(months)) / 1.9)})
    base = natgas_extra_features(hh, st).set_index("month")
    assert "henry_hub_price" not in base.columns and "henry_hub_lag1" in base.columns
    t = pd.Timestamp("2016-06-01")
    hh2, st2 = hh.copy(), st.copy()
    hh2.loc[hh2.month >= t, "henry_hub_price"] *= 4
    st2.loc[st2.month >= t, "eu_gas_storage_full"] += 40
    pert = natgas_extra_features(hh2, st2).set_index("month")
    upto = base.index[base.index <= t]
    num = base.select_dtypes("number").columns
    changed = [c for c in num if not np.allclose(base.loc[upto, c], pert.loc[upto, c], equal_nan=True)]
    assert changed == []


def test_scaler_clip_imputes_a_late_starting_column_after_scaling():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    X[:40, 2] = np.nan                                     # starts late, like TTF
    sc = fit_scaler_clip(X)
    Z = sc.transform(X)
    assert not np.isnan(Z).any() and (Z[:40, 2] == 0).all()
    assert np.nanstd(Z[40:, 2]) > 0.3                      # scaled by its own observed spread
    sc_all_missing = fit_scaler_clip(np.c_[X[:, :2], np.full(60, np.nan)])
    assert (sc_all_missing.transform(np.c_[X[:, :2], np.full(60, np.nan)])[:, 2] == 0).all()
    clean = rng.normal(size=(50, 4))                       # complete columns: unchanged behaviour
    from sklearn.preprocessing import RobustScaler
    ref = RobustScaler().fit(clean).transform(clean)
    assert np.allclose(fit_scaler_clip(clean).transform(clean),
                       np.clip(ref, np.percentile(ref, 1, axis=0), np.percentile(ref, 99, axis=0)))


def test_causal_threshold_is_the_quantile_of_earlier_scores():
    assert threshold_causal_quantile(np.arange(100) / 100, 0.1) == pytest.approx(0.891)
    assert threshold_causal_quantile([], 0.1) == 0.5
    spec = config.COMMODITIES["brent"]
    frame = synthetic_frame(BRENT_COLS, spec, n=150, seed=5)
    wins = two_windows(frame)
    res = run_rolling_origin(frame, BRENT_COLS, frame[spec.primary_label].values, wins, commodity="brent",
                             label_name=spec.primary_label, model_name="LogisticNet", params={"C": 1.0, "l1_ratio": 0.5},
                             top_k=10, verbose=False)
    assert res.threshold_rule == "causal_oow_quantile"
    w1, w2 = res.window_id == 1, res.window_id == 2
    br2 = float(res.train_base_rates[w2][0])
    assert res.thresholds[w2][0] == pytest.approx(np.quantile(res.probs[w1], 1 - br2))


def test_in_fold_screen_is_a_no_op_when_every_column_survives():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(120, 5)), (rng.random(120) < 0.3).astype(int)
    a = pooled_oof_probs(LogisticRegression(max_iter=500), X, y)
    b = pooled_oof_probs(LogisticRegression(max_iter=500), X, y, select_k=5)
    assert np.allclose(a[1], b[1])


def test_month_end_forecaster_uses_only_realised_errors():
    from tensionindex.forecasting.walkforward import walk_forward_month_end
    months = pd.date_range("2010-01-01", "2024-12-01", freq="MS")
    rng = np.random.default_rng(4)
    prices = pd.Series(60 * np.exp(np.cumsum(rng.normal(0, 0.05, len(months)))), index=months)
    gap = pd.Series(rng.normal(0, 0.02, len(months)), index=months)
    wf = walk_forward_month_end(prices, gap, origin_start=pd.Timestamp("2016-01-01"))
    row = wf[(wf.horizon == 1)].iloc[0]                        # origin 2016-01: point = avg(Jan) * (1 + gap on Feb row)
    assert row["point"] == pytest.approx(prices["2016-01-01"] * (1 + gap["2016-02-01"]))
    later = prices.copy(); later[later.index > "2020-06-01"] *= 3       # change only the future
    wf2 = walk_forward_month_end(later, gap, origin_start=pd.Timestamp("2016-01-01"))
    keep = wf.target_month <= "2020-06-01"
    assert np.allclose(wf.loc[keep, ["point", "lo", "hi"]].values, wf2.loc[keep, ["point", "lo", "hi"]].values, equal_nan=True)
    assert wf[wf.horizon == 1]["lo"].notna().sum() > 0          # bands appear once 12 errors are realised


def test_feature_screen_runs_inside_every_fold(monkeypatch):
    """With more columns than k, the screen is fitted on each fold's training rows, never on all rows."""
    import tensionindex.classify.oof as oof_mod
    from sklearn.linear_model import LogisticRegression
    calls = []
    real = oof_mod.rf_topk
    monkeypatch.setattr(oof_mod, "rf_topk", lambda X, y, k, **kw: calls.append(len(X)) or real(X, y, k=k, **kw))
    rng = np.random.default_rng(5)
    X, y = rng.normal(size=(150, 12)), (rng.random(150) < 0.3).astype(int)
    oof_mod.pooled_oof_probs(LogisticRegression(max_iter=500), X, y, n_splits=5, select_k=4)
    assert calls and max(calls) < len(X)                    # every screen saw a strict subset (fold training rows)


def test_hpo_screens_inside_cv_folds(monkeypatch):
    import tensionindex.classify.hpo as hpo_mod
    calls = []
    real = hpo_mod.rf_topk
    monkeypatch.setattr(hpo_mod, "rf_topk", lambda X, y, k, **kw: calls.append(len(X)) or real(X, y, k=k, **kw))
    rng = np.random.default_rng(6)
    X, y = rng.normal(size=(160, 12)), (rng.random(160) < 0.3).astype(int)
    hpo_mod.run_hpo(X, y, model_names=["LogisticNet"], n_trials=2, select_k=4,
                    sample_report={"informative": True, "reason": None})
    assert len(calls) == 5 and max(calls) < len(X)          # one screen per CV fold, shared by all trials
