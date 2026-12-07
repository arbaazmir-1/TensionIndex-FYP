"""Price what-if re-scoring (POST /api/price-scenario, /api/scenarios) and the refreshed event probabilities.

The synthetic tests at the top run in the default suite; the rest need the real pipeline outputs
(``-m realdata``) because they load the model bundles and the feature snapshot.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from tensionindex import config
from tensionindex.export import serving


# ── Pure functions (no pipeline outputs needed) ────────────────────────────────────────────────
def test_slider_group_splits_conflict_disaster_and_price():
    assert serving.slider_group("total_fatalities_lag1") == "conflict"
    assert serving.slider_group("gprt_roll3m") == "conflict"
    assert serving.slider_group("conflict_intensity_score_lag6") == "conflict"
    assert serving.slider_group("disaster_severity_score_roll12m_mean") == "disaster"
    assert serving.slider_group("disaster_count_lag2") == "disaster"
    assert serving.slider_group("price_lag1") is None
    assert serving.slider_group("vix_x_volatility") is None


def _synthetic_preds() -> pd.DataFrame:
    months = pd.date_range("2021-01-01", "2022-12-01", freq="MS")
    rows = []
    for display in (c.display for c in config.COMMODITIES.values()):
        for i, m in enumerate(months):
            rows.append({"month": m.strftime("%Y-%m-01"), "commodity": display, "shock_prob": 0.1 + 0.01 * i,
                         "prob_source": "in_sample" if m.year == 2021 else "oow"})
    return pd.DataFrame(rows)


def test_refresh_event_probabilities_prefers_oow_and_keeps_text():
    preds = _synthetic_preds()
    events = [
        {"id": "a", "date": "2022-02", "start_date": "2022-02-01", "end_date": "2022-04-01",
         "name": "curated", "why_text": "unchanged", "brent_prob": 99.9, "gas_prob": 99.9, "wheat_prob": 99.9},
        {"id": "b", "date": "2021-03", "start_date": "2021-03-01", "end_date": "2021-03-01", "name": "in sample"},
        {"id": "c", "date": "1995-01", "start_date": "1995-01-01", "end_date": "1995-02-01", "name": "before the sample"},
    ]
    out = serving.refresh_event_probabilities(events, preds)

    # 2022-02..2022-04 are rows 13, 14, 15 -> mean 0.1 + 0.01 * 14 = 0.24
    assert out[0]["brent_prob"] == pytest.approx(24.0, abs=0.05)
    assert out[0]["prob_source"] == {"brent": "oow", "gas": "oow", "wheat": "oow"}
    assert out[0]["why_text"] == "unchanged" and out[0]["name"] == "curated"
    assert out[1]["prob_source"]["brent"] == "in_sample"
    assert out[2]["prob_source"] == {"brent": "unavailable", "gas": "unavailable", "wheat": "unavailable"}
    assert out[2]["brent_prob"] is None
    assert events[0]["brent_prob"] == 99.9                       # the input list is not mutated


def test_refresh_event_probabilities_falls_back_to_the_single_date():
    preds = _synthetic_preds()
    out = serving.refresh_event_probabilities([{"id": "d", "date": "2022-06"}], preds)
    assert out[0]["gas_prob"] == pytest.approx((0.1 + 0.01 * 17) * 100, abs=0.05)
    assert out[0]["prob_source"]["gas"] == "oow"


# ── Against the real snapshot, bundles and API ─────────────────────────────────────────────────
realdata = pytest.mark.realdata
FASTAPI_DIR = config.REPO_ROOT / "apps" / "api"


@pytest.fixture(scope="module")
def api():
    if not (config.METRICS / "metrics_manifest.json").exists():
        pytest.skip("no manifest; run the pipeline first")
    from fastapi.testclient import TestClient
    spec = importlib.util.spec_from_file_location("ti_fastapi_whatif", Path(FASTAPI_DIR / "main.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ti_fastapi_whatif"] = mod
    spec.loader.exec_module(mod)
    return mod, TestClient(mod.app)


@pytest.fixture(scope="module")
def snapshot():
    p = FASTAPI_DIR / "feature_snapshot.json"
    if not p.exists():
        pytest.skip("apps/api/feature_snapshot.json missing; run the serve_data stage first")
    return json.loads(p.read_text())


@realdata
def test_snapshot_shape(snapshot):
    assert snapshot["percentile_grid"] == list(range(5, 100, 5))
    assert set(snapshot["commodities"]) == set(config.COMMODITY_KEYS)
    coverage_end = pd.Timestamp(snapshot["feature_coverage_end"])
    for key, snap in snapshot["commodities"].items():
        assert pd.Timestamp(snap["month"]) <= coverage_end
        assert set(snap["groups"]["conflict"]) & set(snap["groups"]["disaster"]) == set()
        for group in ("conflict", "disaster"):
            if snap["groups"][group]:
                assert 0.0 <= snap["neutral_pct"][group] <= 100.0
            for col in snap["groups"][group]:
                assert col in snap["features"]
                table = snap["percentiles"][col]
                assert len(table) == len(snapshot["percentile_grid"])
                known = [v for v in table if v is not None]
                assert known == sorted(known)                    # percentiles are monotone
        for name in ("model", "scaler", "feature_columns", "sidecar"):
            assert (config.REPO_ROOT / snap["bundle"][name]).exists()


@realdata
def test_rescore_is_wired_up(api):
    mod, client = api
    assert client.get("/health").json()["scoring_mode"] == "model_rescore"
    for key in config.COMMODITY_KEYS:
        assert key in mod.BASELINE_PROB


@realdata
def test_price_scenarios_neutral_is_baseline_and_a_spike_raises_brent(api):
    _, client = api
    for key in ("oil", "wheat", "gas"):
        neutral = client.post("/api/price-scenario", json={"commodity": key}).json()
        assert neutral["shockProbability"] == neutral["baselineProbability"]
        assert client.post("/predict", json={"commodity": key}).json()["shockProbability"] == neutral["baselineProbability"]
    def prob(key, **shift):
        return client.post("/api/price-scenario", json={"commodity": key, **shift}).json()

    # the model's own gap feature: a lower close vs the month average lowers Brent, a higher one raises wheat
    down, up = prob("oil", gap=-10), prob("wheat", gap=10)
    assert "me_gap_last" in down["featuresMoved"]
    assert down["shockProbability"] < down["baselineProbability"]
    assert up["shockProbability"] > up["baselineProbability"]
    extreme = client.post("/api/price-scenario", json={"commodity": "oil", "gap": 999, "move": 999, "vol": 999}).json()
    assert 0.0 <= extreme["shockProbability"] <= 100.0
    presets = client.get("/api/scenarios").json()["scenarios"]
    assert presets and all(0.0 <= p["shockProbability"] <= 100.0 for sc in presets for p in sc["predictions"].values())


@realdata
def test_event_probabilities_come_from_the_current_predictions(api):
    _, client = api
    events = client.get("/api/events").json()["events"]
    assert events
    preds = pd.read_csv(config.PREDICTIONS / "all_commodities_predictions.csv")
    expected = serving.refresh_event_probabilities(events, preds)
    for served, want in zip(events, expected):
        assert set(served["prob_source"]) == {"brent", "gas", "wheat"}
        assert set(served["prob_source"].values()) <= {"oow", "in_sample", "live", "unavailable"}
        for field in ("brent_prob", "gas_prob", "wheat_prob"):
            assert served[field] == want[field]                  # already refreshed on disk
        assert served["why_text"] and served["name"]             # curated text untouched
