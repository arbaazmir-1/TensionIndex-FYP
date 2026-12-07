"""metrics_manifest.json (schema 2) and the flat CSV views generated from it."""
from __future__ import annotations

import hashlib
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .. import __version__, config
from ..labels import label_description

SCHEMA_VERSION = 2
LONG_METRICS_FILE = "arima_forecasting_metrics_long.csv"


def _sha(path: Path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def _git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=config.REPO_ROOT, timeout=5).stdout.strip() or None
    except Exception:
        return None


def _f(x):
    try:
        v = float(x)
        return None if np.isnan(v) else v
    except (TypeError, ValueError):
        return None


def _clean(obj):
    """Make a nested structure JSON-safe: NaN and inf become null, numpy scalars become Python.

    The classifier sections (selection, candidates, variants, ablation, pooled) are assembled
    from metric dicts that legitimately contain NaN, and ``json.dump`` would write a bare NaN
    that no strict parser, including the browser's, will read back.
    """
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    return obj


#: probabilistic scores reported next to the threshold metrics
PROB_METRICS = ("test_brier_skill", "test_log_loss", "test_cal_slope", "test_cal_intercept", "test_ece",
                "test_precision_at_k", "test_lift_at_k")


def forecast_headline(fx: pd.DataFrame, key: str) -> dict:
    """h=1 walk-forward MAPE for ARIMA vs naive, MASE, DM p, plus the per-horizon table."""
    wf = fx[(fx.commodity == key) & fx.holdout.str.startswith("walkforward")]
    if wf.empty:
        return {}
    holdout = wf.holdout.iloc[0]

    def val(fam_or_model, metric, h, by="model_family"):
        s = wf[(wf[by] == fam_or_model) & (wf.metric == metric) & (wf.horizon == h)]["value"]
        return _f(s.iloc[0]) if len(s) else None

    arima_model = wf[wf.model_family == "arima"]["model"].iloc[0] if (wf.model_family == "arima").any() else None
    per_h = {}
    for h in sorted(wf.horizon.dropna().unique()):
        h = int(h)
        per_h[str(h)] = {
            fam: {m: val(fam, m, h) for m in ("mape", "rmse", "mase", "ci90_coverage", "dm_p_vs_naive")}
            for fam in ("arima", "arimax", "random_walk", "month_end")
        }
        per_h[str(h)]["baselines"] = {b: val(b, "mape", h, by="model") for b in ("naive", "drift", "seasonal_naive")}
    return {"holdout": holdout, "arima_model": arima_model, "test_start": wf.test_start.iloc[0], "test_end": wf.test_end.iloc[0],
            "h1_mape_arima": val("arima", "mape", 1), "h1_mape_naive": val("naive", "mape", 1, by="model"),
            "h1_mape_random_walk": val("random_walk", "mape", 1), "h1_mase_arima": val("arima", "mase", 1),
            "h1_dm_p_vs_naive": val("arima", "dm_p_vs_naive", 1), "h1_ci90_coverage": val("arima", "ci90_coverage", 1),
            "h1_mape_month_end": val("month_end", "mape", 1), "h1_dm_p_month_end": val("month_end", "dm_p_vs_naive", 1),
            "h1_ci90_coverage_month_end": val("month_end", "ci90_coverage", 1),
            "per_horizon": per_h}


def static_summary(fx: pd.DataFrame, key: str, holdout: str) -> dict:
    s = fx[(fx.commodity == key) & (fx.holdout == holdout)]
    out = {}
    for fam in ("arima", "arimax", "baseline"):
        for model, g in s[s.model_family == fam].groupby("model"):
            out[model] = {m: _f(g[g.metric == m]["value"].iloc[0]) for m in ("mape", "rmse", "mae", "mase", "ci90_coverage") if (g.metric == m).any()}
            out[model]["family"] = fam
            out[model]["converged"] = bool(g["converged"].iloc[0]) if "converged" in g else None
            out[model]["conditional_exog"] = bool(g["conditional_exog"].iloc[0]) if "conditional_exog" in g else False
    return {"train_end": s.train_end.iloc[0] if len(s) else None, "test_start": s.test_start.iloc[0] if len(s) else None,
            "test_end": s.test_end.iloc[0] if len(s) else None, "models": out}


def _pooled_section(ctx) -> dict | None:
    """The one multi-commodity model, its pooled scores and its per-commodity slices."""
    pooled = ctx.notes.get("pooled_classifier")
    if not pooled:
        return None
    keep = ("test_roc", "test_pr", "test_f1", "test_prec", "test_rec", "test_acc", "test_brier", "base_rate",
            "flag_rate", "oow_months", "oow_positives", "threshold", "threshold_rule", "test_start", "test_end",
            *PROB_METRICS)
    def _slice(m):
        out = {k: _clean(m.get(k)) for k in keep}
        out["ci95_roc"] = [_f(m.get("test_roc_auc_lo")), _f(m.get("test_roc_auc_hi"))]
        out["ci95_pr"] = [_f(m.get("test_pr_auc_lo")), _f(m.get("test_pr_auc_hi"))]
        return out
    return {
        "model": pooled.get("model"), "params_source": pooled.get("params_source"),
        "commodities": pooled.get("commodities"), "n_features": pooled.get("n_features"),
        "n_features_shared": pooled.get("n_features_shared"), "n_windows": pooled.get("n_windows"),
        "oow_months": pooled.get("oow_months"), "oow_positives": pooled.get("oow_positives"),
        "threshold_rule": pooled.get("threshold_rule"),
        "metrics": _slice(pooled.get("metrics", {})),
        "per_commodity": {k: _slice(v) for k, v in (pooled.get("per_commodity") or {}).items()},
        "windows": _clean(pooled.get("windows")),
    }


def _volatility_section(ctx) -> dict | None:
    if not ctx.notes.get("volatility"):
        return None
    from ..pipeline.stage_volatility import volatility_manifest
    return _clean(volatility_manifest(ctx))


def _hpo_section(store, key: str) -> dict | None:
    """Provenance of the tuned parameters plus, per candidate, whether its own search was
    informative and where its parameters came from (own search, pooled search or preset)."""
    if not isinstance(store, dict) or key not in store:
        return None
    entry = store[key]
    models = {name: {"cv_pr_auc": _f(m.get("cv_pr_auc")), "informative": m.get("informative", True),
                     "fallback_from": m.get("fallback_from"), "reason": m.get("reason"), "params": m.get("params")}
              for name, m in (entry.get("models") or {}).items()}
    return _clean({**(entry.get("provenance") or {}), "models": models})


def build_manifest(ctx) -> dict:
    fx = ctx.forecasting if ctx.forecasting is not None else pd.DataFrame()
    commodities = {}
    for key, cr in ctx.results.items():
        spec = config.COMMODITIES[key]
        m = cr.metrics
        surv = [s for s in ctx.notes.get("granger", {}).get("survivors_default", []) if s["commodity"] == key]
        live = ctx.live_forecasts.get(key, {})
        commodities[key] = {
            "display": spec.display, "frontend_key": spec.frontend_key, "unit": spec.unit,
            "label": {"name": cr.label, "rule": label_description(spec, cr.label, ctx.label_thresholds.get(key)),
                      "threshold": ctx.label_thresholds.get(key, {}).get(cr.label)},
            "classifier": {
                "model": cr.model_name, "method": cr.method, "train_end": cr.train_end.strftime("%Y-%m-%d"),
                "threshold": _f(cr.threshold), "threshold_rule": cr.threshold_rule, "imbalance": cr.imbalance,
                "features": list(cr.features), "n_features_selected": len(cr.features), "n_features_total": len(cr.feat_cols),
                "oow_months": m.get("oow_months"), "oow_positives": m.get("oow_positives"), "base_rate": _f(m.get("base_rate")),
                "flag_rate": _f(m.get("flag_rate")), "test_start": m.get("test_start"), "test_end": m.get("test_end"),
                "metrics": {k: _f(m.get(k)) for k in ("test_roc", "test_pr", "served_test_roc", "served_test_pr", "test_f1", "test_prec", "test_rec",
                                                      "test_acc", "test_brier", *PROB_METRICS)},
                "k_alert_budget": m.get("k_alert_budget"),
                "brier_skill_reference": m.get("brier_skill_reference"),
                "calibration": m.get("calibration"),
                "threshold_raw": _f(m.get("threshold_raw")),
                "raw_brier_skill": _f(m.get("raw_test_brier_skill")),
                "ci95": {k: [_f(m.get(f"test_{k}_lo")), _f(m.get(f"test_{k}_hi"))] for k in ("roc_auc", "pr_auc", "f1", "precision", "recall")
                         if m.get(f"test_{k}_lo") is not None},
                "degenerate_operating_point": bool(m.get("degenerate_on_test", False)),
                "windows": _clean(cr.windows.to_dict("records")) if cr.windows is not None else None,
                "selection": _clean(cr.notes.get("selection")),
                "candidates": _clean(cr.notes.get("candidates")),
                "variants": _clean(cr.notes.get("variants")),
                "ablation": _clean(cr.notes.get("ablation")),
                "hpo": _hpo_section(ctx.hpo, key),
                "feature_coverage_end": cr.notes.get("feature_coverage_end"),
            },
            "forecasting": {
                "selected_spec": {"order": list(live.get("order", [])), "seasonal": list(live.get("seasonal_order", []))},
                "live": {k: live.get(k) for k in ("model", "last_obs", "horizon", "point_type", "log_space", "converged", "spec_source", "generated")},
                "walkforward": forecast_headline(fx, key) if len(fx) else {},
                "static_fixed_2022_23": static_summary(fx, key, "fixed_2022_23_static") if len(fx) else {},
                "static_last12": static_summary(fx, key, "last12_static") if len(fx) else {},
            },
            "granger_survivors": surv,
        }
    gti_notes = ctx.notes.get("gti", {})
    manifest = {
        "schema_version": SCHEMA_VERSION, "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "package_version": __version__, "git_sha": _git_sha(),
        "run": {"fast": ctx.run.fast, "n_trials": ctx.run.n_trials, "n_boot": ctx.run.n_boot},
        "data_vintages": ctx.vintages, "data_errors": ctx.data_errors,
        "feature_coverage_end": ctx.notes.get("feature_coverage_end"),
        "brent_wb_vs_fred": ctx.notes.get("brent_wb_vs_fred"),
        "commodities": commodities,
        "pooled": _pooled_section(ctx),
        "granger": {"alpha": config.GRANGER_ALPHA, "n_tests_default": ctx.notes.get("granger", {}).get("n_tests_default"),
                    "default_spec": {"x_transform": "dlog (GPR/GEPU) | diff (disaster)", "y_transform": "demean_rolling24 for |log return|",
                                     "directions": ["x_to_y", "y_to_x"], "bh": "per commodity x channel x direction"},
                    "survivors_default": ctx.notes.get("granger", {}).get("survivors_default", []),
                    "survivors_reverse": ctx.notes.get("granger", {}).get("survivors_reverse", []),
                    "exposure": ctx.notes.get("granger", {}).get("exposure")},
        "gti": gti_notes,
        "volatility": _volatility_section(ctx),
        "files": {},
    }
    return manifest


def finalise_files(manifest: dict, paths: list[Path]) -> dict:
    manifest["files"] = {Path(p).name: {"sha256_16": _sha(p), "bytes": Path(p).stat().st_size} for p in paths if Path(p).exists()}
    return manifest


def write_manifest(manifest: dict, path: Path = config.METRICS / "metrics_manifest.json") -> Path:
    from ..pipeline.context import dump_json
    dump_json(manifest, path)
    return path


# ---------------------------------------------------------------------------
BASE_MULTI_COLS = ["commodity", "model", "best_label", "threshold", "imbalance", "test_f1", "test_prec", "test_rec", "test_acc",
                     "test_roc", "test_pr", "test_brier", "test_f1_lo", "test_precision_lo", "test_recall_lo", "test_roc_auc_lo",
                     "test_pr_auc_lo", "test_f1_hi", "test_precision_hi", "test_recall_hi", "test_roc_auc_hi", "test_pr_auc_hi",
                     "selection_note"]
NEW_MULTI_COLS = ["method", "train_end", "threshold_rule", "oow_months", "oow_positives", "base_rate", "flag_rate",
                  "degenerate_operating_point", "test_start", "test_end",
                  "test_brier_skill", "test_log_loss", "test_ece", "test_cal_slope", "test_cal_intercept",
                  "test_precision_at_k", "test_lift_at_k", "k_alert_budget", "selection_rule", "selected_candidate",
                  "n_windows"]


def multi_commodity_metrics_frame(ctx) -> pd.DataFrame:
    rows = []
    for key, cr in ctx.results.items():
        m = dict(cr.metrics)
        row = {c: m.get(c) for c in BASE_MULTI_COLS}
        row.update({"selection_note": "; ".join(filter(None, [
            f"{cr.method}",
            "degenerate operating point on test (screening-only)" if m.get("degenerate_on_test") else None]))})
        sel = cr.notes.get("selection") or {}
        row.update({"method": cr.method, "train_end": cr.train_end.strftime("%Y-%m-%d"), "threshold_rule": cr.threshold_rule,
                    "oow_months": m.get("oow_months"), "oow_positives": m.get("oow_positives"), "base_rate": m.get("base_rate"),
                    "flag_rate": m.get("flag_rate"), "degenerate_operating_point": bool(m.get("degenerate_on_test", False)),
                    "test_start": m.get("test_start"), "test_end": m.get("test_end"),
                    "selection_rule": sel.get("rule"), "selected_candidate": sel.get("selected"),
                    "n_windows": m.get("n_windows")})
        row.update({c: _f(m.get(c)) for c in ("test_brier_skill", "test_log_loss", "test_ece", "test_cal_slope",
                                              "test_cal_intercept", "test_precision_at_k", "test_lift_at_k")})
        row["k_alert_budget"] = m.get("k_alert_budget")
        rows.append(row)
    return pd.DataFrame(rows, columns=BASE_MULTI_COLS + NEW_MULTI_COLS)


def model_metrics_frame(ctx) -> pd.DataFrame:
    """The Brent-only model_metrics.csv view."""
    cr = ctx.results.get("brent")
    if cr is None:
        return pd.DataFrame()
    m = cr.metrics
    return pd.DataFrame([{"model": cr.model_name, "test_roc_auc": m.get("test_roc"), "test_pr_auc": m.get("test_pr"),
                          "test_f1": m.get("test_f1"), "test_precision": m.get("test_prec"), "test_recall": m.get("test_rec"),
                          "test_accuracy": m.get("test_acc"), "threshold": cr.threshold, "n_test_months": m.get("oow_months"),
                          "n_test_positives": m.get("oow_positives"), "note": f"{cr.method} out-of-window predictions, {m.get('test_start')} to {m.get('test_end')}"}])


def feature_importance_frame(ctx) -> pd.DataFrame:
    rows = []
    for key, cr in ctx.results.items():
        shap_s = cr.shap_importance if cr.shap_importance is not None else pd.Series(dtype=float)
        perm = cr.perm_importance if cr.perm_importance is not None else pd.DataFrame(columns=["feature", "importance_mean", "importance_std", "n_windows"])
        perm_i = perm.set_index("feature") if len(perm) else perm
        feats = list(dict.fromkeys(list(shap_s.index) + list(perm["feature"]) if len(perm) else list(shap_s.index)))
        for f in feats:
            rows.append({"commodity": key, "feature": f, "shap_importance": float(shap_s.get(f, 0.0)),
                         "permutation_importance": float(perm_i.loc[f, "importance_mean"]) if len(perm) and f in perm_i.index else 0.0,
                         "permutation_importance_std": float(perm_i.loc[f, "importance_std"]) if len(perm) and f in perm_i.index else 0.0,
                         "n_windows": int(perm_i.loc[f, "n_windows"]) if len(perm) and f in perm_i.index else 0,
                         "evaluated_on": "out_of_window_rows" if cr.method == "rolling_origin" else "test_rows"})
    df = pd.DataFrame(rows)
    return df.sort_values(["commodity", "shap_importance"], ascending=[True, False]).reset_index(drop=True) if len(df) else df
