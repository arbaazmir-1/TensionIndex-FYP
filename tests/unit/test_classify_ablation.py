"""Feature-group ablation, pooled multi-commodity frame and the candidate-selection rule."""
import numpy as np
import pandas as pd
import pytest

from tensionindex import config
from tensionindex.classify.ablation import feature_groups, is_price_feature, run_ablation
from tensionindex.classify.pooled import (BRENT_PRICE_ALIASES, ONEHOT_PREFIX, build_pooled_frame,
                                          common_feature_namespace, map_columns, run_pooled)
from tensionindex.classify.rolling_origin import run_rolling_origin
from tensionindex.classify.selection import select_candidate
from tensionindex.splits import Window

BRENT_COLS = ["price_lag1", "price_roll3m_mean", "rolling_volatility_3m", "rolling_volatility_6m",
              "momentum_1m", "momentum_3m", "month_sin", "month_cos", "monthly_return_lag1",
              "gpr_lag1", "gepu_lag1", "vix_lag1", "total_fatalities_lag1", "disaster_count_lag1",
              "gprc_usa_lag1", "dis_drought_lag1"]
COMMODITY_COLS = ["price_lag1", "price_roll3m", "rolling_vol_3m", "rolling_vol_6m", "momentum_1m",
                  "momentum_3m", "month_sin", "month_cos", "return_lag1", "vol_regime",
                  "gpr_lag1", "gepu_lag1", "vix_lag1", "total_fatalities_lag1", "disaster_count_lag1",
                  "henry_hub_price", "hh_vol_3m", "storage_lag1", "gprc_usa_lag1", "dis_drought_lag1"]


def synthetic_frame(cols, spec, n=180, seed=0, start="2010-01-01", signal=("gpr_lag1",)):
    """A commodity-shaped frame: month, price, monthly_return, every label, and ``cols``."""
    rng = np.random.default_rng(seed)
    months = pd.date_range(start, periods=n, freq="MS")
    frame = pd.DataFrame({"month": months})
    for i, c in enumerate(cols):
        frame[c] = rng.normal(i * 0.1, 1.0, n)
    score = sum(frame[c] for c in signal) + 0.3 * rng.normal(size=n)
    z = (score - score.mean()) / max(float(score.std()), 1e-9)
    # scale the returns to the commodity's own shock threshold: roughly a 10% base rate
    ret = 0.8 * abs(spec.label.threshold or 0.10) * z
    frame["monthly_return"] = ret
    frame["price"] = 50 * np.exp(np.cumsum(ret))
    for name, ls in spec.labels.items():
        series = frame["monthly_return"].abs() if ls.two_sided else frame["monthly_return"]
        thr = ls.threshold if ls.threshold is not None else float(series.quantile(0.9))
        frame[name] = (series > thr).astype(int)
    return frame


def two_windows(frame):
    last = pd.Timestamp(frame["month"].max())
    y2 = last.year - 1
    return [Window(1, pd.Timestamp(f"{y2 - 1}-12-31"), pd.Timestamp(f"{y2}-01-01"), pd.Timestamp(f"{y2}-12-31"), "w1"),
            Window(2, pd.Timestamp(f"{y2}-12-31"), pd.Timestamp(f"{y2 + 1}-01-01"), pd.Timestamp(f"{y2 + 1}-12-31"), "w2")]


# --------------------------------------------------------------------- groups
@pytest.mark.parametrize("cols", [BRENT_COLS, COMMODITY_COLS])
def test_feature_groups_partition_the_feature_list(cols):
    spec = config.COMMODITIES["brent"]
    g = feature_groups(cols, spec)
    assert set(g) == {"price_only", "tension_only", "all"}
    assert g["all"] == list(cols)
    assert not set(g["price_only"]) & set(g["tension_only"])          # disjoint
    assert sorted(g["price_only"] + g["tension_only"]) == sorted(g["all"])   # union is everything
    assert g["price_only"] and g["tension_only"]


def test_price_and_tension_membership():
    price = ["price_lag1", "price_roll3m", "price_roll12m_mean", "price_zscore", "monthly_return_lag3",
             "return_lag12", "momentum_6m", "rolling_volatility_3m_lag1", "rolling_vol_6m", "vol_roll12m",
             "yoy_return", "vol_regime", "volatility_regime", "month_sin", "calendar_month",
             "is_harvest_q_x", "is_planting_q", "is_summer", "is_winter"]
    tension = ["gpr_lag1", "gprt_spike", "gpra_zscore", "gepu_roll3m", "vix_lag2", "enso_lag6",
               "enso_x_harvest", "fao_fpi_pct1m", "inventory_chg_1m", "storage_yoy", "winter_fill_risk",
               "henry_hub_price", "hh_mom_1m", "hh_vol_3m", "total_events_lag1", "total_fatalities_roll6m_mean",
               "disaster_severity_score_lag1", "conflict_intensity_score_zscore", "us_wheat_prod",
               "gprc_ukraine_lag1", "dis_flood_exposure_lag1"]
    assert all(is_price_feature(c) for c in price)
    assert not any(is_price_feature(c) for c in tension)


def test_feature_groups_never_return_a_label_column():
    spec = config.COMMODITIES["wheat"]
    cols = COMMODITY_COLS + list(spec.labels)
    g = feature_groups(cols, spec)
    assert not set(g["all"]) & set(spec.labels)
    assert len(g["all"]) == len(COMMODITY_COLS)


def test_run_ablation_reports_groups_and_paired_deltas():
    spec = config.COMMODITIES["natgas"]
    frame = synthetic_frame(COMMODITY_COLS, spec, n=180, seed=1)
    label = frame[spec.primary_label].values.astype(int)
    out = run_ablation(frame, COMMODITY_COLS, label, two_windows(frame), spec,
                       {"max_iter": 40, "max_depth": 3, "learning_rate": 0.1, "min_samples_leaf": 5},
                       model_name="HistGradBoost", top_k=10, n_boot=60, verbose=False)
    assert set(out["groups"]) == {"price_only", "tension_only", "all"}
    assert out["groups"]["all"]["n_features"] == len(COMMODITY_COLS)
    assert out["groups"]["price_only"]["n_features"] + out["groups"]["tension_only"]["n_features"] == len(COMMODITY_COLS)
    for name in ("delta_all_vs_price", "delta_tension_vs_price"):
        for metric in ("pr_auc", "roc_auc", "brier"):
            d = out[name][metric]
            assert len(d["ci95"]) == 2 and d["ci95"][0] <= d["ci95"][1]
            assert np.isfinite(d["value"])
    # the labels here are driven by a tension column, so adding it must help
    assert out["delta_all_vs_price"]["pr_auc"]["value"] > 0


# --------------------------------------------------------------------- pooled
def test_map_columns_renames_only_the_brent_price_block():
    mapped = map_columns(BRENT_COLS)
    assert "rolling_vol_3m" in mapped and "rolling_volatility_3m" not in mapped
    assert "rolling_vol_6m" in mapped and "price_roll3m" in mapped
    assert "momentum_1m" in mapped and "price_lag1" in mapped          # already shared, untouched
    assert "gpr_lag1" in mapped
    assert map_columns(COMMODITY_COLS) == COMMODITY_COLS               # nothing to rename
    assert set(BRENT_PRICE_ALIASES.values()) <= set(COMMODITY_COLS + ["price_roll6m", "price_roll12m"])


def test_common_feature_namespace_is_the_intersection_after_mapping():
    feat = {"brent": BRENT_COLS, "wheat": COMMODITY_COLS, "natgas": COMMODITY_COLS}
    shared = common_feature_namespace(feat)
    assert "rolling_vol_3m" in shared and "price_roll3m" in shared and "gpr_lag1" in shared
    assert "monthly_return_lag1" not in shared      # brent only
    assert "henry_hub_price" not in shared          # natgas and wheat only
    assert shared == [c for c in map_columns(BRENT_COLS) if c in shared]   # order follows the first frame


def test_build_pooled_frame_stacks_rows_labels_and_one_hots():
    frames, feat = {}, {"brent": BRENT_COLS, "wheat": COMMODITY_COLS, "natgas": COMMODITY_COLS}
    for i, key in enumerate(("brent", "wheat", "natgas")):
        frames[key] = synthetic_frame(feat[key], config.COMMODITIES[key], n=60, seed=i)
    pooled, cols = build_pooled_frame(frames, feat)
    assert len(pooled) == sum(len(f) for f in frames.values())
    assert set(pooled["commodity"]) == {"brent", "wheat", "natgas"}
    onehot = [c for c in cols if c.startswith(ONEHOT_PREFIX)]
    assert len(onehot) == 3 and (pooled[onehot].sum(axis=1) == 1).all()
    assert "rolling_vol_3m" in cols and "rolling_volatility_3m" not in cols
    for key in frames:
        sub = pooled[pooled["commodity"] == key].sort_values("month")
        src = frames[key].sort_values("month")
        spec = config.COMMODITIES[key]
        assert (sub["label"].values == src[spec.primary_label].values).all()
        assert sub["rolling_vol_3m"].values == pytest.approx(
            src["rolling_volatility_3m" if key == "brent" else "rolling_vol_3m"].values)
    assert not pooled[cols].isna().any().any()


def test_run_pooled_scores_every_commodity_slice():
    frames, feat = {}, {"brent": BRENT_COLS, "wheat": COMMODITY_COLS, "natgas": COMMODITY_COLS}
    for i, key in enumerate(("brent", "wheat", "natgas")):
        frames[key] = synthetic_frame(feat[key], config.COMMODITIES[key], n=150, seed=10 + i)
    wins = two_windows(frames["brent"])
    out = run_pooled(frames, feat, wins, {"max_iter": 40, "max_depth": 3, "learning_rate": 0.1, "min_samples_leaf": 5},
                     top_k=10, n_boot=50, verbose=False)
    assert set(out["per_commodity"]) == set(frames)
    assert out["oow_months"] == sum(s["oow_months"] for s in out["per_commodity"].values())
    assert out["threshold_rule"] == "causal_oow_quantile_per_commodity"
    assert 0.0 <= out["metrics"]["test_roc"] <= 1.0 and out["n_features"] == len(out["features"])


# ------------------------------------------------------------------ selection
def test_select_candidate_prefers_the_higher_training_oof_score():
    assert select_candidate({"HistGradBoost": 0.31, "LogisticNet": 0.44}) == "LogisticNet"
    assert select_candidate({"HistGradBoost": 0.44, "LogisticNet": 0.31}) == "HistGradBoost"
    assert select_candidate({"A": float("nan"), "B": 0.01}) == "B"
    assert select_candidate({"A": 0.5, "B": 0.5}, preferred="B") == "B"          # ties go to the spec model
    assert select_candidate({"A": float("nan"), "B": float("nan")}, preferred="B") == "B"


def test_training_oof_score_ignores_out_of_window_labels():
    """The selection score must not move when the final test year's labels are flipped."""
    spec = config.COMMODITIES["natgas"]
    frame = synthetic_frame(COMMODITY_COLS, spec, n=170, seed=5)
    wins = two_windows(frame)
    y = frame[spec.primary_label].values.astype(int)
    flipped = y.copy()
    last = (frame["month"].values >= np.datetime64(wins[-1].test_start)) & \
           (frame["month"].values <= np.datetime64(wins[-1].test_end))
    flipped[last] = 1 - flipped[last]          # only rows no window ever trains on
    params = {"max_iter": 40, "max_depth": 3, "learning_rate": 0.1, "min_samples_leaf": 5}
    kw = dict(commodity="natgas", label_name=spec.primary_label, model_name="HistGradBoost", params=params,
              top_k=10, collect_train_oof=True, verbose=False)
    a = run_rolling_origin(frame, COMMODITY_COLS, y, wins, **kw)
    b = run_rolling_origin(frame, COMMODITY_COLS, flipped, wins, **kw)
    assert np.isfinite(a.mean_train_oof_pr_auc)
    assert a.mean_train_oof_pr_auc == pytest.approx(b.mean_train_oof_pr_auc)
    assert a.train_oof_pr.keys() == b.train_oof_pr.keys()
    assert not np.array_equal(a.labels, b.labels)          # the test rows really did change


# --------------------------------------------------------------- calibration
def test_rolling_origin_calibration_keeps_flags_and_ranking_metrics():
    spec = config.COMMODITIES["brent"]
    frame = synthetic_frame(BRENT_COLS, spec, n=200, seed=5)
    windows = two_windows(frame)
    label = frame[spec.primary_label].values.astype(int)
    res = run_rolling_origin(frame, BRENT_COLS, label, windows, commodity="brent", label_name=spec.primary_label,
                             model_name="LogisticNet", params={"C": 1.0, "l1_ratio": 0.5}, top_k=8,
                             collect_train_oof=True, verbose=False)
    assert res.probs_cal is not None and res.thresholds_cal is not None
    assert len(res.probs_cal) == len(res.probs) == len(res.thresholds_cal)
    # flags are identical on raw and calibrated scores with their own thresholds
    assert np.array_equal(res.probs >= res.thresholds, res.probs_cal >= res.thresholds_cal)
    # inside every window the map is monotone, so the ranking is unchanged
    for w in np.unique(res.window_id):
        m = res.window_id == w
        assert np.all(np.diff(res.probs_cal[m][np.argsort(res.probs[m], kind="stable")]) >= 0)
    s = res.pooled_summary(n_boot=50)
    assert s["calibration"]["method"] == "platt_train_oof"
    assert s["calibration"]["windows_total"] == len(res.artifacts)
    assert "raw_test_brier_skill" in s and np.isfinite(s["test_brier_skill"])
    # ranking metrics come from the raw scores
    from tensionindex.classify.metrics import safe_roc_auc
    assert np.isclose(s["test_roc"], safe_roc_auc(res.labels, res.probs))
    # a rule that needs no training OOF keeps the raw scores only
    raw = run_rolling_origin(frame, BRENT_COLS, label, windows, commodity="brent", label_name=spec.primary_label,
                             model_name="LogisticNet", params={"C": 1.0, "l1_ratio": 0.5}, top_k=8,
                             threshold_rule="alert_budget", collect_train_oof=False, verbose=False)
    assert raw.probs_cal is None and raw.pooled_summary(n_boot=20)["calibration"] is None


def test_rolling_origin_calibration_survives_windows_with_too_few_positives():
    spec = config.COMMODITIES["brent"]
    frame = synthetic_frame(BRENT_COLS, spec, n=200, seed=7)
    windows = two_windows(frame)
    month = frame["month"]
    label = np.zeros(len(frame), dtype=int)
    tr1 = np.where((month <= windows[0].train_end).values)[0]
    label[tr1[[5, 60, 120]]] = 1                     # three training positives in the first window
    te1 = np.where(windows[0].masks(month)[1])[0]
    te2 = np.where(windows[1].masks(month)[1])[0]
    label[te1[[2, 7]]] = 1
    label[te2[[4]]] = 1
    res = run_rolling_origin(frame, BRENT_COLS, label, windows, commodity="brent", label_name=spec.primary_label,
                             model_name="LogisticNet", params={"C": 1.0, "l1_ratio": 0.5}, top_k=8,
                             collect_train_oof=True, verbose=False)
    assert res.probs_cal is not None and len(res.probs_cal) == len(res.probs)
    summary = res.calibration_summary
    assert summary["windows_total"] == len(res.artifacts) and summary["windows_calibrated"] <= summary["windows_total"]
    for art in res.artifacts.values():
        assert art.calibrator is not None
        m = res.window_id == art.window.idx
        if not art.calibrator.fitted:
            assert np.allclose(res.probs_cal[m], res.probs[m])   # identity map for a starved window
    assert np.array_equal(res.probs >= res.thresholds, res.probs_cal >= res.thresholds_cal)
