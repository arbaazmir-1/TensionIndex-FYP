"""FastAPI smoke test against the real pipeline outputs (skipped when the manifest is absent)."""
import importlib.util
import sys
from pathlib import Path

import pytest

from tensionindex import config

pytestmark = pytest.mark.realdata


@pytest.fixture(scope="module")
def client():
    if not (config.METRICS / "metrics_manifest.json").exists():
        pytest.skip("no manifest; run the pipeline first")
    from fastapi.testclient import TestClient
    spec = importlib.util.spec_from_file_location("ti_fastapi_main", Path(config.REPO_ROOT / "apps" / "api" / "main.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ti_fastapi_main"] = mod
    spec.loader.exec_module(mod)
    return TestClient(mod.app)


def test_health_and_manifest(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["manifest_generated"]
    m = client.get("/api/manifest").json()
    assert m["schema_version"] == 2 and set(m["commodities"]) == {"brent", "wheat", "natgas"}


def test_predict_and_forecast_points(client):
    r = client.post("/predict", json={"commodity": "oil"}).json()
    assert 0 <= r["shockProbability"] <= 100
    pts = r["forecast"]["points"]
    assert pts and all(len(p["label"]) == 7 for p in pts)          # calendar labels YYYY-MM
    info = r["modelInfo"]
    assert info["forecastModel"] and info["clfType"] and "validatedExogNote" in info
    assert r["forecast"]["forecastStale"] in (True, False)


def test_metrics_endpoints(client):
    rows = client.get("/api/arima-forecasts").json()
    assert len(rows) == 3 and all("naiveMape" in r for r in rows)
    clf = client.get("/api/classifier-metrics").json()
    assert set(clf) == {"oil", "wheat", "gas"} and all("baseRate" in v for v in clf.values())
    fe = client.get("/api/forecast-evaluation").json()
    assert any(h.startswith("walkforward") for h in fe["oil"])
    gti = client.get("/api/gti/composite").json()
    assert gti["method"] and gti["gti"] >= 0
    shap = client.get("/api/shap?commodity=wheat").json()
    assert isinstance(shap, list)
    fs = client.get("/api/forecast-series/gas").json()
    assert fs["series"] and "forecastStale" in fs
