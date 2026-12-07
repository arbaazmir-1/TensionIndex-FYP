"""JSON files consumed by the Express and FastAPI servers. Everything is built from the
manifest and the pipeline frames.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config

KEY_TO_EXPRESS = {"brent": "brent", "wheat": "wheat", "natgas": "gas"}
EXPRESS_TO_KEY = {v: k for k, v in KEY_TO_EXPRESS.items()}

# The two what-if slider groups. A feature column belongs to a group when its name starts with
# one of these prefixes; everything else is held at its observed value when a slider moves.
CONFLICT_PREFIXES: tuple[str, ...] = (
    "total_events", "total_fatalities", "conflict_intensity_score", "fatalities_rolling",
    "protest_", "riot_", "battle_", "violence_", "explosion_", "gprc_", "gpr_", "gprt_", "gpra_",
)
DISASTER_PREFIXES: tuple[str, ...] = (
    "disaster_count", "disaster_severity_score", "total_deaths", "total_affected", "dis_",
)
SLIDER_PREFIXES: dict[str, tuple[str, ...]] = {"conflict": CONFLICT_PREFIXES, "disaster": DISASTER_PREFIXES}
PERCENTILE_GRID: list[int] = list(range(5, 100, 5))          # p05 .. p95 in steps of 5


def _dump(obj, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return path


def granger_rows(granger: pd.DataFrame) -> list[dict]:
    """Express schema (+ new fields): the stationary-input tests in both directions (``x_to_y``
    predictor -> commodity, ``y_to_x`` the reverse) plus the separate ``exposure`` family (each
    commodity's own country-level geopolitical risk)."""
    return [{"commodity": KEY_TO_EXPRESS.get(r.commodity, r.commodity), "exog_variable": r.predictor, "label": r.label,
             "channel": r.channel, "lag": int(r.lag), "f_statistic": round(float(r.f_stat), 4),
             "p_value": round(float(r.p_value), 6), "p_value_fdr": round(float(r.p_bh), 6), "validated_fdr": bool(r.fdr_reject),
             "x_transform": r.x_transform, "y_transform": r.y_transform, "n_obs": int(r.n_obs),
             "spec": r.spec, "direction": r.direction}
            for r in granger.itertuples() if r.spec in ("default", "exposure")]


def reliability_notes(key: str, c: dict) -> list[str]:
    cl, w = c["classifier"], c["forecasting"].get("walkforward", {})
    notes = []
    m = cl["metrics"]
    if cl.get("degenerate_operating_point"):
        notes.append(f"Operating point flags {cl.get('flag_rate', 0):.0%} of months against a {cl.get('base_rate', 0):.0%} base rate: "
                     "screening-only; use the ranking metrics (ROC/PR-AUC)")
    if (cl.get("oow_positives") or 0) < 10:
        notes.append(f"Only {cl.get('oow_positives')} shock months in {cl.get('oow_months')} out-of-window months: wide confidence intervals")
    if m.get("test_roc") is not None and m["test_roc"] < 0.6:
        notes.append(f"ROC-AUC {m['test_roc']:.2f}: weak ranking skill")
    if w.get("h1_dm_p_vs_naive") is not None and w["h1_dm_p_vs_naive"] > 0.10:
        notes.append(f"ARIMA one-step forecasts are not significantly better than a random walk (DM p={w['h1_dm_p_vs_naive']:.2f})")
    if cl.get("method") == "rolling_origin":
        notes.append(f"Expanding-window retraining; final model trained to {cl.get('train_end')}")
    if c.get("granger_survivors"):
        notes.append("Granger survivor(s) on stationary inputs: " + "; ".join(f"{s['label']} lag {s['lag']}" for s in c["granger_survivors"]))
    else:
        notes.append("No tension index Granger-causes this commodity's returns or volatility on stationary inputs")
    return notes


def low_confidence(c: dict) -> bool:
    cl = c["classifier"]
    m = cl["metrics"]
    ci = cl.get("ci95", {}).get("roc_auc", [None, None])
    return bool(cl.get("degenerate_operating_point") or (m.get("test_roc") or 0) < 0.6 or (ci[0] is not None and ci[0] < 0.5))


def model_metadata(manifest: dict) -> dict:
    out = {}
    for key, c in manifest["commodities"].items():
        cl, fc = c["classifier"], c["forecasting"]
        w = fc.get("walkforward", {})
        live = fc.get("live", {})
        out[key] = {
            "commodity": key, "frontend_key": config.COMMODITIES[key].frontend_key, "display": c["display"],
            "label": c["label"]["rule"], "method": cl["method"], "train_end": cl["train_end"],
            "clf_type": cl["model"], "clf_auc_reported": cl["metrics"].get("test_roc"), "clf_pr_auc": cl["metrics"].get("test_pr"),
            "clf_threshold": cl["threshold"], "clf_threshold_rule": cl["threshold_rule"], "clf_f1": cl["metrics"].get("test_f1"),
            "clf_precision": cl["metrics"].get("test_prec"), "clf_recall": cl["metrics"].get("test_rec"),
            "clf_base_rate": cl.get("base_rate"), "clf_oow_months": cl.get("oow_months"), "clf_oow_positives": cl.get("oow_positives"),
            "clf_roc_ci95": cl.get("ci95", {}).get("roc_auc"), "degenerate_operating_point": cl.get("degenerate_operating_point"),
            "clf_calibration": (cl.get("calibration") or {}).get("method"),
            "forecast_model": live.get("model") or w.get("arima_model"), "forecast_holdout": w.get("holdout"),
            "forecast_h1_mape": w.get("h1_mape_arima"), "forecast_h1_naive_mape": w.get("h1_mape_naive"),
            "forecast_h1_mase": w.get("h1_mase_arima"), "forecast_h1_dm_p_vs_naive": w.get("h1_dm_p_vs_naive"),
            "forecast_h1_ci90_coverage": w.get("h1_ci90_coverage"), "forecast_last_obs": live.get("last_obs"),
            # the walk-forward h=1 numbers under the field names the frontend reads
            "forecast_rmse": (w.get("per_horizon", {}).get("1", {}).get("arima", {}) or {}).get("rmse"),
            "forecast_mape": w.get("h1_mape_arima"),
            "forecast_train_end": w.get("test_start"), "forecast_test_start": w.get("test_start"), "forecast_test_end": w.get("test_end"),
            "reliability_notes": reliability_notes(key, c), "low_confidence": low_confidence(c),
            "feature_coverage_end": cl.get("feature_coverage_end"),
        }
    return out


def prices_json(preds: pd.DataFrame) -> dict:
    out = {}
    for key, spec in config.COMMODITIES.items():
        g = preds[preds.commodity == spec.display].sort_values("month")
        out[KEY_TO_EXPRESS[key]] = [{"date": r.month, "price": round(float(r.price), 2)} for r in g.itertuples()]
    return out


def seed_json(preds: pd.DataFrame, manifest: dict) -> dict:
    seed = {}
    for key, spec in config.COMMODITIES.items():
        g = preds[preds.commodity == spec.display].sort_values("month")
        if g.empty:
            continue
        last, prev = g.iloc[-1], (g.iloc[-2] if len(g) > 1 else g.iloc[-1])
        complete = g[g.get("features_complete", pd.Series(True, index=g.index)).astype(bool)]
        last_complete = complete.iloc[-1] if len(complete) else last
        seed[key] = {
            "frontend_key": spec.frontend_key, "display_name": spec.display,
            "last_date": last.month, "last_price": float(last.price), "prev_price": float(prev.price),
            "last_shock_prob": float(last.shock_prob), "last_shock_prob_source": str(last.prob_source),
            "features_complete": bool(last.get("features_complete", True)),
            "last_complete_features_date": last_complete.month, "last_complete_features_shock_prob": float(last_complete.shock_prob),
            "threshold": float(last.threshold),
            "price_history": [{"date": r.month, "price": float(r.price)} for r in g.itertuples()],
        }
    return seed


def feature_seed(seed: dict) -> dict:
    return {v["frontend_key"]: {"last_date": v["last_date"], "last_price": v["last_price"], "last_shock_prob": v["last_shock_prob"],
                                "features_complete": v["features_complete"], "last_complete_features_date": v["last_complete_features_date"]}
            for v in seed.values()}


# ---------------------------------------------------------------------------
# What-if scoring: the feature snapshot the API re-scores the real model on
# ---------------------------------------------------------------------------
def slider_group(col: str) -> str | None:
    """"conflict", "disaster" or None: which what-if slider moves this feature column."""
    for group, prefixes in SLIDER_PREFIXES.items():
        if col.startswith(prefixes):
            return group
    return None


def _clean(v) -> float | None:
    f = float(v)
    return None if not np.isfinite(f) else f


def _percentile_of(values: np.ndarray, x: float) -> float:
    """Where x sits in ``values`` on a 0-100 scale (mean rank, the scipy 'mean' convention)."""
    v = values[np.isfinite(values)]
    if not len(v) or not np.isfinite(x):
        return 50.0
    below = float(np.count_nonzero(v < x))
    equal = float(np.count_nonzero(v == x))
    return float(np.clip((below + 0.5 * equal) / len(v) * 100.0, 0.0, 100.0))


def feature_snapshot(ctx) -> dict:
    """The last fully covered feature row per commodity plus everything the API needs to move the
    two what-if sliders on the real model.

    For each commodity: the feature vector of the last frame month whose conflict features are
    complete (month <= ``ctx.notes['feature_coverage_end']``), which columns each slider group
    moves, the training-row percentile table (p05..p95, step 5) for those columns, the snapshot's
    own percentile inside each group (the neutral slider position) and the model bundle file names.
    """
    coverage_end = ctx.notes.get("feature_coverage_end")
    coverage_ts = pd.Timestamp(coverage_end) if coverage_end else None
    out: dict = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "feature_coverage_end": None if coverage_ts is None else coverage_ts.strftime("%Y-%m-%d"),
        "percentile_grid": list(PERCENTILE_GRID),
        "slider_groups": {g: list(p) for g, p in SLIDER_PREFIXES.items()},
        "note": ("Each slider sets every feature column in its group to the training-row value at the "
                 "requested percentile (linear interpolation in the percentile table). At the neutral "
                 "percentile the group keeps its observed snapshot values, so the neutral setting "
                 "reproduces the baseline probability exactly."),
        "commodities": {},
    }
    for key, cr in (ctx.results or {}).items():
        frame = (ctx.frames or {}).get(key)
        if frame is None or not len(cr.feat_cols):
            continue
        months = pd.DatetimeIndex(frame["month"].values)
        covered = frame[months <= coverage_ts] if coverage_ts is not None else frame
        if not len(covered):
            covered = frame
        row = covered.iloc[-1]
        latest = frame.iloc[-1]                  # latest month: the row price scenarios start from
        train = frame[months <= pd.Timestamp(cr.train_end)]
        feat_cols = list(cr.feat_cols)

        groups: dict[str, list[str]] = {g: [] for g in SLIDER_PREFIXES}
        for col in feat_cols:
            g = slider_group(col)
            if g is not None:
                groups[g].append(col)

        percentiles: dict[str, list[float | None]] = {}
        neutral: dict[str, float] = {}
        for g, cols in groups.items():
            own = []
            for col in cols:
                tv = pd.to_numeric(train[col], errors="coerce").to_numpy(dtype=float)
                qs = np.nanpercentile(tv, PERCENTILE_GRID) if np.isfinite(tv).any() else np.full(len(PERCENTILE_GRID), np.nan)
                percentiles[col] = [_clean(q) for q in qs]
                own.append(_percentile_of(tv, float(pd.to_numeric(row[col], errors="coerce"))))
            # 2 dp so a client can send the neutral position back verbatim and hit it exactly
            neutral[g] = round(float(np.median(own)), 2) if own else 50.0

        out["commodities"][key] = {
            "key": key,
            "frontend_key": config.COMMODITIES[key].frontend_key if key in config.COMMODITIES else key,
            "display": cr.display,
            "month": pd.Timestamp(row["month"]).strftime("%Y-%m-%d"),
            "train_end": pd.Timestamp(cr.train_end).strftime("%Y-%m-%d"),
            "n_train_rows": int(len(train)),
            "features": {c: _clean(pd.to_numeric(row[c], errors="coerce")) for c in feat_cols},
            "latest_month": pd.Timestamp(latest["month"]).strftime("%Y-%m-%d"),
            "latest_features": {c: _clean(pd.to_numeric(latest[c], errors="coerce")) for c in feat_cols},
            "groups": groups,
            "percentiles": percentiles,
            "neutral_pct": neutral,
            "bundle": {
                "model": f"models/{key}_model.pkl",
                "scaler": f"models/{key}_scaler.pkl",
                "feature_columns": f"models/{key}_feature_columns.pkl",
                "sidecar": f"models/{key}_bundle.json",
            },
        }
    return out


# ---------------------------------------------------------------------------
# Curated events: probabilities re-read from the current predictions
# ---------------------------------------------------------------------------
_EVENT_PROB_FIELD = {"brent": "brent_prob", "gas": "gas_prob", "wheat": "wheat_prob"}


def _event_months(event: dict) -> pd.DatetimeIndex | None:
    start = event.get("start_date") or event.get("startDate") or event.get("date")
    end = event.get("end_date") or event.get("endDate") or start
    if not start:
        return None
    try:
        s, e = pd.Timestamp(str(start)), pd.Timestamp(str(end))
    except (ValueError, TypeError):
        return None
    if e < s:
        s, e = e, s
    return pd.date_range(s.to_period("M").to_timestamp(), e.to_period("M").to_timestamp(), freq="MS")


def refresh_event_probabilities(events: list[dict], preds: pd.DataFrame) -> list[dict]:
    """Rewrite each curated event's per-commodity shock probability from the current predictions.

    The mean ``shock_prob`` over the event months, preferring out-of-window rows; ``prob_source``
    records which rows were used per commodity ("oow", "in_sample", "live" or "unavailable").
    Every curated text field is left exactly as it was.
    """
    p = preds.copy()
    p["month"] = pd.to_datetime(p["month"])
    by_display = {d: g for d, g in p.groupby("commodity")}
    out = []
    for event in events:
        e = dict(event)
        months = _event_months(e)
        sources: dict[str, str] = {}
        for express_key, key in EXPRESS_TO_KEY.items():
            field = _EVENT_PROB_FIELD[express_key]
            display = config.COMMODITIES[key].display if key in config.COMMODITIES else key
            rows = by_display.get(display)
            window = rows[rows["month"].isin(months)] if (rows is not None and months is not None) else None
            if window is None or not len(window):
                e[field], sources[express_key] = None, "unavailable"
                continue
            oow = window[window["prob_source"] == "oow"]
            used = oow if len(oow) else window
            source = "oow" if len(oow) else str(used["prob_source"].mode().iloc[0])
            e[field] = round(float(used["shock_prob"].mean()) * 100.0, 1)
            sources[express_key] = source
        e["prob_source"] = sources
        out.append(e)
    return out


def refresh_event_gti(events: list[dict], gti_series: dict[str, list[dict]]) -> list[dict]:
    """Recompute each event's GTI statistics from the current index: the global series for windows
    starting at or after ``GTI_GLOBAL_START``, the Africa long-run series for earlier ones (recorded
    in ``gti_series``). Mean GTI over the event window, mean over the 12 months before it, a z-score
    against that whole series, and the wording of ``gti_assessment``. Text fields are left untouched."""
    if not gti_series:
        return events
    stats = {}
    for name, rows in gti_series.items():
        g = pd.DataFrame(rows)
        g = g.set_index(pd.to_datetime(g["date"]))["gti"].astype(float).sort_index()
        stats[name] = (g, float(g.mean()), float(g.std(ddof=0)) or 1.0)
    out = []
    for e in events:
        e = dict(e)
        months = _event_months(e)
        if months is None or len(months) == 0:
            out.append(e)
            continue
        name = "global" if months.min() >= config.GTI_GLOBAL_START or "africa_long_run" not in stats else "africa_long_run"
        g, mu, sd = stats[name]
        win = g.reindex(months).dropna()
        pre_idx = pd.date_range(months.min() - pd.DateOffset(months=12), months.min() - pd.DateOffset(months=1), freq="MS")
        pre = g.reindex(pre_idx).dropna()
        if len(win):
            em = float(win.mean())
            z = (em - mu) / sd
            e["event_mean"] = round(em, 1)
            e["pre_mean"] = round(float(pre.mean()), 1) if len(pre) else None
            e["gti_z"] = round(float(z), 3)
            e["gti_assessment"] = ("strongly elevated" if z >= 1.0 else "elevated" if z >= 0.5
                                   else "suppressed" if z <= -0.5 else "not elevated")
            e["gti_months_covered"] = int(len(win))
        else:
            e["event_mean"] = None; e["pre_mean"] = None; e["gti_z"] = None
            e["gti_assessment"] = "outside GTI coverage"
            e["gti_months_covered"] = 0
        e["gti_series"] = name
        e["gti_source"] = f"gti_live.json ({name})"
        out.append(e)
    return out


def _path_rows(df: pd.DataFrame, month_col: str) -> list[dict]:
    return [{"month": pd.Timestamp(r[month_col]).strftime("%Y-%m-01"), **({"model": r["model"]} if "model" in r else {}),
             **{k: _clean(r.get(k)) for k in ("actual", "point", "lo", "hi")}} for r in df.to_dict("records")]


def forecast_paths(ctx) -> dict:
    """Walk-forward forecasts per horizon and model, per commodity, so the dashboard draws the
    forecast charts from data."""
    return {KEY_TO_EXPRESS.get(key, key): {
                "models": sorted(wf["model"].unique().tolist()),
                "walkforward": {str(int(h)): _path_rows(g.sort_values(["target_month", "model"]), "target_month")
                                for h, g in wf.groupby("horizon")}}
            for key, wf in (ctx.walkforward or {}).items()}


def write_serving(ctx, manifest: dict, preds: pd.DataFrame, *, express_dir: Path = config.EXPRESS_DATA,
                  seed_path: Path = config.FASTAPI_SEED) -> list[Path]:
    written = []
    written.append(_dump(forecast_paths(ctx), seed_path.parent / "forecast_paths.json"))
    written.append(_dump(granger_rows(ctx.granger), express_dir / "granger.json"))
    written.append(_dump(model_metadata(manifest), express_dir / "model_metadata.json"))
    written.append(_dump(prices_json(preds), express_dir / "prices.json"))
    seed = seed_json(preds, manifest)
    written.append(_dump(seed, seed_path))
    written.append(_dump(feature_seed(seed), express_dir / "feature_seed.json"))
    written.append(_dump(feature_snapshot(ctx), seed_path.parent / "feature_snapshot.json"))
    events_path = express_dir / "events.json"
    if events_path.exists():
        events = json.loads(events_path.read_text())
        gti_live = json.loads((config.METRICS / "gti_live.json").read_text()) if (config.METRICS / "gti_live.json").exists() else {}
        written.append(_dump(refresh_event_gti(refresh_event_probabilities(events, preds), gti_live), events_path))
    gti_live = config.METRICS / "gti_live.json"
    if gti_live.exists():
        series = json.loads(gti_live.read_text())
        for rows in series.values():
            for r in rows:
                r.setdefault("gti_raw", r.get("gti"))
        written.append(_dump(series, express_dir / "gti.json"))
    return written
