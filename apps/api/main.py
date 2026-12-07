"""TensionIndex FastAPI backend: serves the pipeline outputs and re-scores the classifier for price scenarios."""
from __future__ import annotations

import csv
import json
import math
import warnings
from datetime import date
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

warnings.filterwarnings("ignore")

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent.parent
OUTPUTS = REPO_ROOT / "outputs"
METRICS_DIR = OUTPUTS / "metrics"
PREDS_DIR = OUTPUTS / "predictions"
FIGS_DIR = OUTPUTS / "figures"
EXPRESS_DIR = REPO_ROOT / "apps" / "server" / "data"

FRONTEND_TO_INTERNAL = {"oil": "brent", "wheat": "wheat", "gas": "natgas"}
INTERNAL_TO_FRONTEND = {v: k for k, v in FRONTEND_TO_INTERNAL.items()}
INTERNAL_TO_EXPRESS_PRICE = {"brent": "brent", "wheat": "wheat", "natgas": "gas"}
DISPLAY = {"brent": "Brent Crude Oil", "wheat": "Wheat (US SRW)", "natgas": "Natural Gas (Europe)"}


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def load_json(path: Path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def _f(x, default=None):
    try:
        v = float(x)
        return default if np.isnan(v) else v
    except (TypeError, ValueError):
        return default


# ── Load at startup ────────────────────────────────────────────────────────────
MANIFEST: dict = load_json(METRICS_DIR / "metrics_manifest.json", {}) or {}
if not MANIFEST:
    print("⚠  metrics_manifest.json missing: run `python -m tensionindex run --stage all`")
COMMODITIES: dict = MANIFEST.get("commodities", {})
FORECAST_LONG: list = load_csv(METRICS_DIR / "arima_forecasting_metrics_long.csv")
FEAT_IMP: list = load_csv(METRICS_DIR / "feature_importance.csv")
ALL_PREDS: list = load_csv(PREDS_DIR / "all_commodities_predictions.csv")
ARIMA_LIVE: dict = load_json(METRICS_DIR / "arima_live_forecasts.json", {}) or {}
LIT_BENCH: dict = load_json(METRICS_DIR / "literature_benchmarks.json", {}) or {}
GTI_SERIES: dict = load_json(METRICS_DIR / "gti_live.json", None) or load_json(EXPRESS_DIR / "gti.json", {}) or {}
GTI_DATA: list = GTI_SERIES.get("global", [])     # headline series
SEED: dict = load_json(HERE / "seed.json", {}) or {}
EVENTS_DATA: list = load_json(EXPRESS_DIR / "events.json", []) or []
PRICES_DATA: dict = load_json(EXPRESS_DIR / "prices.json", {"brent": [], "gas": [], "wheat": []})
META_DATA: dict = load_json(EXPRESS_DIR / "model_metadata.json", {}) or {}
SNAPSHOT: dict = load_json(HERE / "feature_snapshot.json", {}) or {}
FORECAST_PATHS: dict = load_json(HERE / "forecast_paths.json", {}) or {}

print(f"✓  TensionIndex FastAPI loaded: manifest {MANIFEST.get('generated')} (git {MANIFEST.get('git_sha')}), "
      f"{len(FORECAST_LONG)} forecast rows, {len(GTI_DATA)} GTI rows, {len(ALL_PREDS)} prediction rows")
for k, v in SEED.items():
    print(f"   {k}: last_date={v.get('last_date')} last_prob={v.get('last_shock_prob', 0):.4f} ({v.get('last_shock_prob_source')})")


# ── What-if scoring (price scenarios; zero shifts = baseline) ──
def _load_bundles() -> dict:
    out: dict = {}
    for key, snap in (SNAPSHOT.get("commodities") or {}).items():
        files = snap.get("bundle") or {}
        try:
            side = json.loads((REPO_ROOT / files["sidecar"]).read_text())
            feat_cols, features = list(side["feat_cols"]), list(side["features"])
            out[key] = {
                "model": joblib.load(REPO_ROOT / files["model"]),
                "scaler": joblib.load(REPO_ROOT / files["scaler"]),
                "feat_cols": feat_cols, "features": features,
                "feat_idx": [feat_cols.index(f) for f in features],
                "clip_lo": np.asarray(side["clip_lo"], dtype=float),
                "clip_hi": np.asarray(side["clip_hi"], dtype=float),
                "threshold": float(side.get("threshold", 0.5)),
                "calibration": side.get("calibration"),
            }
        except Exception as exc:                                       # noqa: BLE001 - baseline falls back to the stored prediction
            print(f"⚠  what-if bundle for {key} unavailable ({exc}): /predict falls back to the illustrative delta")
    return out


BUNDLES: dict = _load_bundles()


def _score_row(key: str, values: dict) -> float:
    b = BUNDLES[key]
    x = np.array([[np.nan if values.get(c) is None else float(values[c]) for c in b["feat_cols"]]], dtype=float)
    xs = np.clip(b["scaler"].transform(x), b["clip_lo"], b["clip_hi"])
    xs = np.where(np.isnan(xs), 0.0, xs)          # same imputation as classify.preprocess.ScalerClip
    return _apply_calibration(float(b["model"].predict_proba(xs[:, b["feat_idx"]])[:, 1][0]), b.get("calibration"))


def _apply_calibration(p: float, cal: dict | None) -> float:
    """Platt map recorded in the bundle sidecar."""
    if not cal or not cal.get("fitted"):
        return p
    q = min(max(p, 1e-12), 1 - 1e-12)
    z = math.log(q / (1 - q))
    return 1.0 / (1.0 + math.exp(-(float(cal["a"]) * z + float(cal["b"]))))


def _base(snap: dict) -> tuple[dict, str | None]:
    """Feature row and month the scenarios start from: the latest month (falls back to the last fully covered one)."""
    return snap.get("latest_features") or snap["features"], snap.get("latest_month") or snap.get("month")


def _snapshot_baseline(key: str) -> float | None:
    snap = (SNAPSHOT.get("commodities") or {}).get(key)
    if not snap or key not in BUNDLES:
        return None
    try:
        return _score_row(key, _base(snap)[0])
    except Exception as exc:                                           # noqa: BLE001
        print(f"⚠  baseline re-score failed for {key}: {exc}")
        return None


BASELINE_PROB: dict = {k: p for k in (SNAPSHOT.get("commodities") or {}) if (p := _snapshot_baseline(k)) is not None}
SNAPSHOT_SOURCE: dict = {}
for _k, _snap in (SNAPSHOT.get("commodities") or {}).items():
    _row = next((r for r in ALL_PREDS if r.get("commodity") == _snap.get("display") and r.get("month") == _base(_snap)[1]), None)
    SNAPSHOT_SOURCE[_k] = (_row or {}).get("prob_source", "oow")
if BASELINE_PROB:
    print("   what-if re-scoring active: "
          + ", ".join(f"{k} {_base((SNAPSHOT.get('commodities') or {})[k])[1][:7]} base={v:.4f}" for k, v in BASELINE_PROB.items()))


# Price scenario: shifts on the snapshot row, expressed in plain price terms; only columns the bundle uses are moved.
PRICE_SHIFTS = {
    "gap": {"me_gap_last": 1.0, "me_gap_last5": 0.5},                  # close vs month average, additive (fraction)
    "move": {"momentum_1m": 1.0, "momentum_3m": 1.0, "momentum_6m": 1.0, "hh_mom_1m": 1.0, "hh_mom_3m": 1.0, "return_lag1": 1.0},
    "vol": ("rolling_volatility_3m", "rolling_vol_3m", "rolling_vol_6m", "vol_roll3m", "vol_roll6m", "vol_roll12m",
            "hh_vol_3m", "me_intramonth_vol"),                         # scaled by (1 + pct)
}


PRICE_RANGES = {"gap": [-30, 30], "move": [-30, 30], "vol": [-80, 200]}


def applicable_inputs(commodity: str) -> list[str]:
    """Inputs that map to a feature the classifier uses and change its probability somewhere in their range."""
    used = set((BUNDLES.get(commodity) or {}).get("features", []))
    base = BASELINE_PROB.get(commodity)
    out = []
    for key, cols in PRICE_SHIFTS.items():
        if base is None or not used & set(cols):
            continue
        probs = [price_scenario(commodity, **{key: v})["probability"] for v in PRICE_RANGES[key]]
        if any(abs(p - base) > 1e-3 for p in probs):
            out.append(key)
    return out


PRICE_PRESETS = [
    {"id": "late_spike", "label": "Late-month spike", "description": "Last close 10 points higher relative to the month's average", "gap": 10.0, "move": 0.0, "vol": 0.0},
    {"id": "rally", "label": "Rally", "description": "Close 5 points above the month's average after an 8 point higher monthly move", "gap": 5.0, "move": 8.0, "vol": 0.0},
    {"id": "sell_off", "label": "Sell-off", "description": "Close 10 points lower vs the average, monthly move 8 points lower, volatility up 50%", "gap": -10.0, "move": -8.0, "vol": 50.0},
    {"id": "calm", "label": "Calm market", "description": "Intramonth and rolling volatility 40% lower", "gap": 0.0, "move": 0.0, "vol": -40.0},
]


def price_scenario(commodity: str, gap: float = 0.0, move: float = 0.0, vol: float = 0.0) -> dict | None:
    """Re-score the classifier after shifting its price features (percent inputs); zeros reproduce the baseline. None if no bundle."""
    snap = (SNAPSHOT.get("commodities") or {}).get(commodity)
    baseline = BASELINE_PROB.get(commodity)
    if not snap or baseline is None:
        return None
    used = set(BUNDLES[commodity]["features"])
    row, month = _base(snap)
    row, moved = dict(row), []
    for col in used:
        if row.get(col) is None:
            continue
        if col in PRICE_SHIFTS["gap"]:
            row[col] += gap / 100 * PRICE_SHIFTS["gap"][col]
        elif col in PRICE_SHIFTS["move"]:
            row[col] += move / 100 * PRICE_SHIFTS["move"][col]
        elif col in PRICE_SHIFTS["vol"]:
            row[col] *= max(0.0, 1 + vol / 100)
        else:
            continue
        moved.append(col)
    prob = _score_row(commodity, row)
    return {"probability": prob, "baseline": baseline, "month": month, "featuresMoved": sorted(moved),
            "threshold": BUNDLES[commodity]["threshold"], "source": SNAPSHOT_SOURCE.get(commodity)}


# ── Helpers ────────────────────────────────────────────────────────────────────
def prob_to_risk(prob: float) -> str:
    pct = prob * 100
    if pct >= 60:
        return "high"
    if pct >= 35:
        return "elevated"
    return "low"


def get_latest_valid_gti() -> dict:
    return next((r for r in reversed(GTI_DATA) if r.get("conflict_sub", 0) > 0), GTI_DATA[-1] if GTI_DATA else {})


def _long_rows(commodity: str, **filters) -> list[dict]:
    out = []
    for r in FORECAST_LONG:
        if r["commodity"] != commodity:
            continue
        if all(str(r.get(k)) == str(v) for k, v in filters.items()):
            out.append(r)
    return out


def _metric(commodity: str, holdout: str, model_family: str, metric: str, horizon: int | None = None) -> float | None:
    for r in FORECAST_LONG:
        if (r["commodity"] == commodity and r["holdout"] == holdout and r["model_family"] == model_family and r["metric"] == metric
                and (horizon is None or _f(r["horizon"]) == horizon)):
            return _f(r["value"])
    return None


def get_feature_importance(commodity: str, n: int = 6) -> list[dict]:
    colors = ["#C8963C", "#C8963CAA", "#4A6B8A", "#4A6B8AAA", "#4A7C59", "#4A7C59AA", "#8C8C8C", "#8C8C8C66"]
    rows = [r for r in FEAT_IMP if r.get("commodity", "brent") == commodity]
    rows = sorted(rows, key=lambda r: -_f(r["shap_importance"], 0))[:n]
    return [{"feature": r["feature"], "label": r["feature"].replace("_", " ").title(),
             "importance": round(_f(r["shap_importance"], 0), 4), "color": colors[i % len(colors)],
             "evaluatedOn": r.get("evaluated_on")} for i, r in enumerate(rows)]


SLIDER_NOTES = {
    "model_rescore": ("Scenario inputs shift the model's own price features (last close vs the month's average, "
                      "last month's move, recent volatility); the promoted classifier is re-scored on the full "
                      "feature vector. Other features stay at their last fully covered observed values."),
    "illustrative_delta": "Baseline from the stored predictions; the classifier bundle is not loaded, so scenarios are unavailable.",
}


def get_model_info(commodity: str, scoring_mode: str = "illustrative_delta") -> dict:
    c = COMMODITIES.get(commodity, {})
    cl, fc = c.get("classifier", {}), c.get("forecasting", {})
    m, w, live = cl.get("metrics", {}), fc.get("walkforward", {}), fc.get("live", {})
    spec = fc.get("selected_spec", {})
    h1 = (w.get("per_horizon") or {}).get("1", {})
    arima_h1 = h1.get("arima", {}) or {}
    arimax_h1 = h1.get("arimax", {}) or {}
    static_fixed = fc.get("static_fixed_2022_23", {}).get("models", {})
    arimax_static = next(({**v, "model": k} for k, v in static_fixed.items() if v.get("family") == "arimax"), None)
    surv = c.get("granger_survivors", [])
    return {
        "commodity": commodity,
        "label": c.get("label", {}).get("rule"),
        "clfType": cl.get("model", "Unknown"), "clfMethod": cl.get("method"), "clfTrainEnd": cl.get("train_end"),
        "clfRocAuc": m.get("test_roc", 0.0) or 0.0, "clfRocCi95": cl.get("ci95", {}).get("roc_auc"),
        "clfPrAuc": m.get("test_pr", 0.0) or 0.0, "clfBaseRate": cl.get("base_rate"),
        "clfThreshold": cl.get("threshold", 0.5), "clfThresholdRule": cl.get("threshold_rule"),
        "clfF1": m.get("test_f1", 0.0) or 0.0, "clfPrecision": m.get("test_prec", 0.0) or 0.0, "clfRecall": m.get("test_rec", 0.0) or 0.0,
        "clfOowMonths": cl.get("oow_months"), "clfOowPositives": cl.get("oow_positives"),
        "clfDegenerate": cl.get("degenerate_operating_point", False),
        "forecastModel": live.get("model") or w.get("arima_model"), "forecastOrder": spec.get("order"),
        "forecastSeasonalOrder": spec.get("seasonal"), "forecastHoldout": w.get("holdout"),
        "forecastRmse": arima_h1.get("rmse"), "forecastMape": w.get("h1_mape_arima"), "forecastMase": w.get("h1_mase_arima"),
        "forecastNaiveMape": w.get("h1_mape_naive"), "forecastDmPvsNaive": w.get("h1_dm_p_vs_naive"),
        "forecastCi90Coverage": w.get("h1_ci90_coverage"), "forecastPointType": live.get("point_type"),
        "arimaxType": (arimax_static or {}).get("model"), "arimaxOrder": spec.get("order"),
        "arimaxRmse": (arimax_static or {}).get("rmse"), "arimaxMae": (arimax_static or {}).get("mae"), "arimaxMape": (arimax_static or {}).get("mape"),
        "arimax": None if arimax_static is None else {
            "model": arimax_static.get("model"), "rmse": arimax_static.get("rmse"), "mae": arimax_static.get("mae"),
            "mape": arimax_static.get("mape"), "converged": arimax_static.get("converged"), "conditionalExog": True,
            "holdout": "fixed_2022_23_static", "h1WalkforwardMape": arimax_h1.get("mape")},
        "validatedExog": [s["predictor"] for s in surv] or None,
        "validatedExogNote": ("Granger survivors on stationary inputs (per-commodity BH, alpha 0.10): "
                              + "; ".join(f"{s['label']} lag {s['lag']} ({s['channel']})" for s in surv)) if surv
                             else "No tension index Granger-causes this commodity's returns or volatility once both series are made stationary.",
        "sliderNote": SLIDER_NOTES.get(scoring_mode, SLIDER_NOTES["illustrative_delta"]),
        "featureCoverageEnd": cl.get("feature_coverage_end"),
    }


def build_forecast_points(commodity: str) -> tuple[list[dict], dict]:
    """12 months of history plus the live forecast; past-dated forecast months are dropped and reported in meta."""
    rows = PRICES_DATA.get(INTERNAL_TO_EXPRESS_PRICE.get(commodity, commodity), [])
    hist = rows[-12:] if len(rows) >= 12 else rows
    hist_points = [{"label": r["date"][:7], "value": float(r["price"]), "upperBand": None, "lowerBand": None, "isForecast": False}
                   for r in hist]
    arima = ARIMA_LIVE.get(commodity, {})
    series = arima.get("series", [])
    today = date.today().strftime("%Y-%m-01")
    future = [s for s in series if s["date"] >= today]
    meta = {"model": arima.get("model"), "lastObs": arima.get("last_obs"), "pointType": arima.get("point_type"),
            "generated": arima.get("generated"), "forecastStale": bool(series) and not future,
            "monthsDropped": len(series) - len(future), "horizon": len(future)}
    if not future:
        return hist_points, meta
    last_price = float(hist[-1]["price"]) if hist else float(future[0]["point"])
    bridge = {"label": (hist[-1]["date"][:7] if hist else "last"), "value": last_price, "upperBand": future[0]["ci_upper"],
              "lowerBand": future[0]["ci_lower"], "isForecast": True}
    pts = [{"label": s["date"][:7], "value": s["point"], "upperBand": s["ci_upper"], "lowerBand": s["ci_lower"], "isForecast": True}
           for s in future[:12]]
    return hist_points + [bridge] + pts, meta


# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(title="TensionIndex API", description="Commodity shock prediction dashboard API", version="0.4.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
if FIGS_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGS_DIR)), name="figures")

CommodityKey = Literal["oil", "wheat", "gas"]

class PriceScenarioRequest(BaseModel):
    commodity: CommodityKey
    gap: float = 0.0      # late-month close vs the month's average, percentage points
    move: float = 0.0     # last month's move, percentage points
    vol: float = 0.0      # recent volatility, percent change

    @field_validator("gap", "move")
    @classmethod
    def clamp_pct(cls, v: float) -> float:
        return float(np.clip(v, -30.0, 30.0))

    @field_validator("vol")
    @classmethod
    def clamp_vol(cls, v: float) -> float:
        return float(np.clip(v, -80.0, 200.0))


class PredictRequest(BaseModel):
    commodity: CommodityKey


def _low_confidence(commodity: str) -> tuple[bool, str | None]:
    meta = META_DATA.get(commodity, {})
    if meta:
        return bool(meta.get("low_confidence")), " ".join(meta.get("reliability_notes", [])) or None
    return False, None


def _scenario_payload(commodity: str, gap: float, move: float, vol: float) -> dict:
    internal = FRONTEND_TO_INTERNAL[commodity]
    scored = price_scenario(internal, gap, move, vol)
    if scored is None:
        raise HTTPException(status_code=503, detail="Classifier bundle or feature snapshot unavailable; price scenarios are off.")
    prob = scored["probability"]
    return {"commodity": commodity, "shockProbability": round(prob * 100, 1), "baselineProbability": round(scored["baseline"] * 100, 1),
            "riskLevel": prob_to_risk(prob), "threshold": round(scored["threshold"] * 100, 1), "snapshotMonth": scored["month"],
            "featuresMoved": scored["featuresMoved"], "inputs": {"gap": gap, "move": move, "vol": vol}}


@app.post("/api/price-scenario")
def price_scenario_endpoint(req: PriceScenarioRequest) -> dict:
    return _scenario_payload(req.commodity, req.gap, req.move, req.vol)


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    internal = FRONTEND_TO_INTERNAL[req.commodity]
    seed = SEED.get(internal, {})
    snap = (SNAPSHOT.get("commodities") or {}).get(internal)
    if internal in BASELINE_PROB and snap:
        mode, baseline = "model_rescore", BASELINE_PROB[internal]
        baseline_date, baseline_source, features_complete = _base(snap)[1], SNAPSHOT_SOURCE.get(internal), True
    else:
        mode, baseline = "illustrative_delta", seed.get("last_shock_prob", 0.3)
        baseline_date, baseline_source = seed.get("last_date"), seed.get("last_shock_prob_source")
        features_complete = seed.get("features_complete", True)
    pts, fmeta = build_forecast_points(internal)
    low, note = _low_confidence(internal)
    response = {
        "commodity": req.commodity,
        "shockProbability": round(baseline * 100, 1),
        "baselineProbability": round(baseline * 100, 1),
        "baselineSource": baseline_source,
        "baselineDate": baseline_date,
        "featuresComplete": features_complete,
        "riskLevel": prob_to_risk(baseline),
        "scoringMode": mode,
        "snapshotMonth": baseline_date if mode == "model_rescore" else None,
        "scoringNote": SLIDER_NOTES[mode],
        "forecast": {"commodity": req.commodity, "points": pts, **fmeta},
        "featureImportance": get_feature_importance(internal),
        "modelInfo": get_model_info(internal, mode),
        "low_confidence": low,
    }
    if note:
        response["forecast_note"] = note
    return response


@app.get("/api/overview")
def overview() -> dict:
    results = []
    for comm_key in ["oil", "wheat", "gas"]:
        internal = FRONTEND_TO_INTERNAL[comm_key]
        seed = SEED.get(internal, {})
        last_price, prev_price = seed.get("last_price"), seed.get("prev_price")
        shock_prob = seed.get("last_shock_prob", 0.0)
        thr = seed.get("threshold", 0.35)
        change = ((last_price - prev_price) / prev_price * 100.0) if last_price and prev_price else None
        results.append({"commodity": comm_key, "latest_price": round(last_price, 2) if last_price is not None else None,
                        "latest_date": seed.get("last_date"), "change_30d_pct": round(change, 2) if change is not None else None,
                        "shock_probability": round(shock_prob, 4), "threshold": thr, "elevated": shock_prob >= thr,
                        "prob_source": seed.get("last_shock_prob_source"), "features_complete": seed.get("features_complete", True),
                        "as_of": seed.get("last_complete_features_date")})
    latest_gti = get_latest_valid_gti()
    g = MANIFEST.get("gti", {})
    return {"commodities": results,
            "gti": {"gti": latest_gti.get("gti", 0), "conflict_sub": latest_gti.get("conflict_sub", 0),
                    "climate_sub": latest_gti.get("climate_sub", 0), "date": latest_gti.get("date"),
                    "method": (g.get("global") or {}).get("method"), "coverage_end": g.get("coverage_end")},
            "feature_coverage_end": MANIFEST.get("feature_coverage_end")}


@app.get("/api/scenarios")
def scenarios() -> dict:
    """Named price presets, each scored for every commodity."""
    out = []
    for sc in PRICE_PRESETS:
        preds = {k: _scenario_payload(k, sc["gap"], sc["move"], sc["vol"]) for k in FRONTEND_TO_INTERNAL}
        out.append({**sc, "predictions": preds})
    applicable = {k: applicable_inputs(internal) for k, internal in FRONTEND_TO_INTERNAL.items()}
    return {"scenarios": out, "ranges": PRICE_RANGES, "applicable": applicable}


@app.get("/api/events")
def events_endpoint() -> dict:
    return {"events": EVENTS_DATA}


@app.get("/api/gti/composite")
def gti_composite() -> dict:
    r = get_latest_valid_gti()
    if not r:
        raise HTTPException(status_code=503, detail="GTI data unavailable")
    g = MANIFEST.get("gti", {})
    d = g.get("global") or {}
    gti_val = r.get("gti", 0)
    all_gti = [row.get("gti", 0) for row in GTI_DATA]

    def _series(name: str) -> dict | None:
        s = g.get(name)
        if not s:
            return None
        rows = GTI_SERIES.get(name, [])
        return {k: s.get(k) for k in ("method", "n_countries", "start", "reference_window", "disaster_reference_window",
                                      "corr_time_gti", "estimate", "regions", "selection_rule", "excluded_late_start")} | {
            "latest": rows[-1] if rows else None, "historicalMax": round(max(x["gti"] for x in rows), 1) if rows else None}

    return {"date": r.get("date", ""), "gti": gti_val, "conflict_sub": r.get("conflict_sub", 0), "climate_sub": r.get("climate_sub", 0),
            "n_countries": r.get("n_countries"), "estimated": bool(r.get("estimated")), "source": r.get("source"),
            "estimate": d.get("estimate"),
            "riskLevel": "high" if gti_val >= 60 else "elevated" if gti_val >= 30 else "low",
            "historicalMax": round(max(all_gti), 1) if all_gti else 0,
            "method": d.get("method"), "coverage_end": g.get("coverage_end"), "reference_window": d.get("reference_window"),
            "n_stable_countries": d.get("n_countries"), "corr_with_time": d.get("corr_time_gti"),
            "series": {"global": _series("global"), "africa_long_run": _series("africa_long_run")},
            "note": ("Conflict sub-score = fatalities per covered country-month on the countries ACLED has covered since "
                     "2018, scaled so 100 = the 2018-2019 maximum. The disaster sub-score uses EM-DAT on a fixed 2003-2019 "
                     "reference. Values above 100 mean 'above the reference range'.")}


@app.get("/api/gti")
def gti_timeseries() -> dict:
    g = MANIFEST.get("gti", {})
    return {"series": GTI_SERIES, "headline": "global", "weights": {"conflict": 0.6, "disaster": 0.4},
            "method": {k: (g.get(k) or {}).get("method") for k in GTI_SERIES},
            "full_mean": {k: round(sum(r["gti"] for r in rows) / len(rows), 2) if rows else None for k, rows in GTI_SERIES.items()}}


@app.get("/api/model-metadata")
def model_metadata() -> dict:
    return META_DATA


@app.get("/api/classifier-metrics")
def classifier_metrics() -> dict:
    out = {}
    for internal, c in COMMODITIES.items():
        cl, m = c.get("classifier", {}), c.get("classifier", {}).get("metrics", {})
        out[INTERNAL_TO_FRONTEND[internal]] = {
            "commodity": c.get("display"), "model": cl.get("model"), "method": cl.get("method"), "trainEnd": cl.get("train_end"),
            "bestLabel": c.get("label", {}).get("name"), "labelRule": c.get("label", {}).get("rule"),
            "threshold": cl.get("threshold"), "thresholdRule": cl.get("threshold_rule"),
            "testF1": m.get("test_f1"), "testPrecision": m.get("test_prec"), "testRecall": m.get("test_rec"), "testAcc": m.get("test_acc"),
            "testRoc": m.get("test_roc"), "testPr": m.get("test_pr"), "testBrier": m.get("test_brier"),
            "baseRate": cl.get("base_rate"), "flagRate": cl.get("flag_rate"), "oowMonths": cl.get("oow_months"),
            "oowPositives": cl.get("oow_positives"), "testStart": cl.get("test_start"), "testEnd": cl.get("test_end"),
            "ci95": cl.get("ci95"), "degenerate": cl.get("degenerate_operating_point"),
            "calibration": (cl.get("calibration") or {}).get("method"),
            "promotionCheck": cl.get("promotion_check"), "windows": cl.get("windows"),
        }
    return out


def _forecast_row(internal: str) -> dict:
    c = COMMODITIES.get(internal, {})
    w = c.get("forecasting", {}).get("walkforward", {})
    h1 = (w.get("per_horizon") or {}).get("1", {})
    ar = h1.get("arima", {}) or {}
    return {"commodity": c.get("display", DISPLAY.get(internal)), "model": w.get("arima_model"), "holdout": w.get("holdout"), "horizon": 1,
            "rmse": ar.get("rmse"), "mae": None, "mape": ar.get("mape"), "mase": ar.get("mase"), "ci90Coverage": ar.get("ci90_coverage"),
            "naiveMape": w.get("h1_mape_naive"), "randomWalkMape": w.get("h1_mape_random_walk"), "dmPvsNaive": w.get("h1_dm_p_vs_naive"),
            "nTrain": None, "nTest": None, "trainEnd": w.get("test_start"), "testStart": w.get("test_start"), "testEnd": w.get("test_end"),
            "aic": None, "converged": True}


@app.get("/api/arima-forecasts")
def arima_forecasts() -> list:
    return [_forecast_row(k) for k in COMMODITIES]


@app.get("/api/arimax-forecasts")
def arimax_forecasts() -> list:
    out = []
    for internal, c in COMMODITIES.items():
        fc = c.get("forecasting", {})
        static = fc.get("static_fixed_2022_23", {})
        for model, v in static.get("models", {}).items():
            if v.get("family") == "arimax":
                out.append({"commodity": c.get("display"), "model": model, "holdout": "fixed_2022_23_static", "rmse": v.get("rmse"),
                            "mae": v.get("mae"), "mape": v.get("mape"), "converged": v.get("converged"), "conditionalExog": True,
                            "trainEnd": static.get("train_end"), "testStart": static.get("test_start"), "testEnd": static.get("test_end"),
                            "h1WalkforwardMape": ((fc.get("walkforward", {}).get("per_horizon") or {}).get("1", {}).get("arimax", {}) or {}).get("mape")})
    return out


@app.get("/api/forecast-evaluation")
def forecast_evaluation(commodity: str | None = Query(default=None)) -> dict:
    keys = [FRONTEND_TO_INTERNAL.get(commodity, commodity)] if commodity else list(COMMODITIES)
    out = {}
    for k in keys:
        rows = _long_rows(k)
        by_holdout: dict = {}
        for r in rows:
            h = by_holdout.setdefault(r["holdout"], {"trainEnd": r["train_end"], "testStart": r["test_start"], "testEnd": r["test_end"], "models": {}})
            m = h["models"].setdefault(r["model"], {"family": r["model_family"], "converged": r.get("converged"), "conditionalExog": r.get("conditional_exog"), "byHorizon": {}})
            hz = r["horizon"] if r["horizon"] not in ("", "nan") else "all"
            hz = str(int(float(hz))) if hz != "all" else hz
            m["byHorizon"].setdefault(hz, {})[r["metric"]] = _f(r["value"])
        out[INTERNAL_TO_FRONTEND.get(k, k)] = by_holdout
    return out


@app.get("/api/forecast-series/{commodity}")
def forecast_series(commodity: str) -> dict:
    internal = FRONTEND_TO_INTERNAL.get(commodity, commodity)
    arima = ARIMA_LIVE.get(internal)
    if not arima:
        raise HTTPException(status_code=404, detail=f"No live forecast for '{commodity}'. Run the pipeline first.")
    today = date.today().strftime("%Y-%m-01")
    future = [s for s in arima.get("series", []) if s["date"] >= today]
    return {"commodity": commodity, "generated": arima.get("generated"), "nObs": arima.get("n_obs"), "lastObs": arima.get("last_obs"),
            "model": arima.get("model"), "specSource": arima.get("spec_source"), "pointType": arima.get("point_type"),
            "horizon": arima.get("horizon"), "aic": arima.get("aic"), "converged": arima.get("converged"),
            "series": arima.get("series", []), "futureSeries": future, "forecastStale": not future and bool(arima.get("series")),
            "monthEndSeries": arima.get("month_end_series", [])}


@app.get("/api/literature-benchmarks")
def literature_benchmarks() -> dict:
    """Published reference points per commodity, non-comparable studies and chance levels."""
    return {"references": {INTERNAL_TO_FRONTEND[k]: LIT_BENCH.get(k, []) for k in ("brent", "wheat", "natgas")},
            "notComparable": LIT_BENCH.get("not_comparable", []), "chanceLevels": LIT_BENCH.get("chance_levels"),
            "howToRead": LIT_BENCH.get("how_to_read"), "compareRule": LIT_BENCH.get("compare_rule"),
            "sourceOfTruth": LIT_BENCH.get("source_of_truth")}


@app.get("/api/shock-history/{commodity}")
def shock_history(commodity: str) -> list:
    """Monthly shock probabilities (calibrated) with the label, threshold and where each number comes from."""
    internal = FRONTEND_TO_INTERNAL.get(commodity, commodity)
    if internal not in DISPLAY:
        raise HTTPException(404, f"unknown commodity {commodity!r}")
    return [{"month": r["month"], "price": _f(r.get("price")), "monthlyReturn": _f(r.get("monthly_return")),
             "actualShock": int(_f(r.get("actual_shock"), 0)), "shockProb": _f(r.get("shock_prob")),
             "threshold": _f(r.get("threshold")), "predictedShock": int(_f(r.get("predicted_shock"), 0)),
             "probSource": r.get("prob_source"), "featuresComplete": r.get("features_complete", "True") == "True"}
            for r in ALL_PREDS if r.get("commodity") == DISPLAY[internal]]


@app.get("/api/forecast-paths/{commodity}")
def forecast_paths(commodity: str, horizon: int = Query(default=1)) -> dict:
    """Walk-forward forecasts at one horizon, every model."""
    internal = FRONTEND_TO_INTERNAL.get(commodity, commodity)
    block = FORECAST_PATHS.get(INTERNAL_TO_EXPRESS_PRICE.get(internal, internal))
    if block is None:
        raise HTTPException(404, f"no forecast paths for {commodity!r}: run the serve_data stage")
    wf = block.get("walkforward", {})
    if str(horizon) not in wf:
        raise HTTPException(404, f"horizon {horizon} not available (have {sorted(wf, key=int)})")
    return {"commodity": commodity, "horizon": horizon, "models": block.get("models", []),
            "walkforward": wf[str(horizon)]}


@app.get("/api/shap")
def shap_importance(commodity: str = Query(default="oil")) -> list:
    internal = FRONTEND_TO_INTERNAL.get(commodity, commodity)
    rows = [r for r in FEAT_IMP if r.get("commodity", "brent") == internal]
    return [{"feature": r["feature"], "label": r["feature"].replace("_", " ").title(), "shapImportance": _f(r["shap_importance"], 0.0),
             "permutationImportance": _f(r["permutation_importance"], 0.0), "permutationImportanceStd": _f(r.get("permutation_importance_std"), 0.0),
             "nWindows": int(_f(r.get("n_windows"), 0)), "evaluatedOn": r.get("evaluated_on")} for r in rows]


@app.get("/api/manifest")
def manifest() -> dict:
    return MANIFEST


@app.get("/health")
def health() -> dict:
    rescoring = sorted(BASELINE_PROB)
    return {"status": "ok", "manifest_generated": MANIFEST.get("generated"), "git_sha": MANIFEST.get("git_sha"),
            "gti_rows": len(GTI_DATA), "forecast_rows": len(FORECAST_LONG), "events": len(EVENTS_DATA), "seed_keys": list(SEED.keys()),
            "feature_coverage_end": MANIFEST.get("feature_coverage_end"), "figures_dir": str(FIGS_DIR),
            "scoring_mode": "model_rescore" if len(rescoring) == len(FRONTEND_TO_INTERNAL) else "illustrative_delta",
            "rescoring_commodities": rescoring, "snapshot_month": _base(SNAPSHOT["commodities"]["brent"])[1] if BASELINE_PROB else None,
            "note": "/predict re-scores the promoted classifier on the snapshot feature row when the model bundles load, "
                    "otherwise it serves the stored baseline; every metric comes from metrics_manifest.json"}
