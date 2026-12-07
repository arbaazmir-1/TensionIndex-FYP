"""Feature-group ablation: what does the tension block add over own-price features alone?

The whole project rests on one claim, that conflict and disaster signals carry information a
price-only model does not already have. This module tests it the only honest way: run the same
rolling-origin machinery three times on the same windows, the same hyperparameters and the same
threshold rule, changing nothing but the feature set, then compare the pooled out-of-window
scores with a paired block bootstrap on the shared rows.

Groups
------
``price_only``    own-price level, lag, return, momentum and volatility columns plus the
                  seasonal calendar flags.
``tension_only``  everything else: ACLED conflict, EM-DAT disasters, GPR/GPRT/GPRA/GPRC, GEPU,
                  VIX, ENSO, FAO, inventories, storage, Henry Hub and commodity fundamentals.
``all``           the feature list as the main model sees it.

The two subsets are disjoint and their union is ``all``, so nothing is silently dropped.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from ..labels import label_columns
from ..splits import Window
from .metrics import classification_summary, paired_block_bootstrap, safe_pr_auc, safe_roc_auc
from .rolling_origin import RollingOriginResult, run_rolling_origin

#: own-price blocks: levels, lags, returns, momentum and volatility, under both naming schemes
#: (Brent ``rolling_volatility_3m`` / ``monthly_return_lag1`` and the wheat / NatGas
#: ``rolling_vol_3m`` / ``return_lag1``)
PRICE_PREFIXES = ("price_", "monthly_return", "return_lag", "momentum_", "rolling_vol", "vol_roll",
                  "yoy_return", "volatility_regime", "vol_regime", config.MONTH_END_PREFIX)
#: seasonal calendar columns, which are a property of the month and not of any tension source
CALENDAR_PREFIXES = ("month_sin", "month_cos", "calendar_month", "quarter", "is_harvest_q",
                     "is_planting_q", "is_plant_q", "is_summer", "is_winter")

ABLATION_CSV = "ablation_metrics.csv"
GROUP_ORDER = ("price_only", "tension_only", "all")


def is_price_feature(col: str) -> bool:
    """True for own-price and seasonal-calendar columns, false for every tension source.

    Deliberately prefix based: the parallel ``gprc_`` (country geopolitical risk) and ``dis_``
    (commodity disaster exposure) blocks land in the tension group without needing a rule of
    their own, and so does anything else added later.
    """
    return col.startswith(PRICE_PREFIXES) or col.startswith(CALENDAR_PREFIXES)


def feature_groups(feat_cols, spec: config.CommoditySpec) -> dict[str, list[str]]:
    """Partition ``feat_cols`` into price_only, tension_only and all (order preserved).

    Label columns are subtracted first: the frame carries every label the spec declares, and a
    label that slipped into a feature list would make the ablation meaningless.
    """
    labels = set(label_columns(spec))
    cols = [c for c in feat_cols if c not in labels]
    price = [c for c in cols if is_price_feature(c)]
    tension = [c for c in cols if not is_price_feature(c)]
    return {"price_only": price, "tension_only": tension, "all": cols}


def _brier(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((p - y) ** 2)) if len(y) else float("nan")


def _group_metrics(res: RollingOriginResult, n_features: int) -> dict:
    thr = float(np.median(res.thresholds)) if len(res.thresholds) else 0.5
    s = classification_summary(res.labels, res.probs, thr, base_rate_ref=res.train_base_rates)
    s.update(res.calibrated_prob_metrics())   # Brier skill on the calibrated probabilities, like the headline
    return {"n_features": int(n_features), "test_roc": s["test_roc"], "test_pr": s["test_pr"],
            "test_brier": s["test_brier"], "test_brier_skill": s["test_brier_skill"]}


def _delta(res_a: RollingOriginResult, res_b: RollingOriginResult, *, n_boot: int, block: int,
           seed: int) -> dict:
    """Paired block-bootstrap difference a - b on the rows both runs scored."""
    if not np.array_equal(np.asarray(res_a.months), np.asarray(res_b.months)):
        raise ValueError("ablation runs are not row-aligned; they must share windows and labels")
    y = res_a.labels
    out = {}
    cal = res_a.probs_cal is not None and res_b.probs_cal is not None
    for name, fn in (("pr_auc", safe_pr_auc), ("roc_auc", safe_roc_auc), ("brier", _brier)):
        # Brier on the calibrated probabilities, like the group table; ranking metrics on raw scores
        a, b = (res_a.probs_cal, res_b.probs_cal) if (name == "brier" and cal) else (res_a.probs, res_b.probs)
        d = paired_block_bootstrap(y, a, b, fn, block=block, n_boot=n_boot, seed=seed)
        out[name] = {"value": d["value"], "ci95": d["ci95"], "share_positive": d["share_positive"]}
    return out


def run_ablation(frame: pd.DataFrame, feat_cols: list[str], label: np.ndarray, windows: list[Window],
                 spec: config.CommoditySpec, params: dict, *, model_name: str | None = None,
                 top_k: int = 30,
                 threshold_rule: str = "causal_oow_quantile", label_name: str | None = None,
                 n_boot: int = 1000, block: int = 6, seed: int = config.RANDOM_STATE,
                 verbose: bool = True) -> dict:
    """Run the rolling origin once per feature group and compare the pooled scores.

    Identical windows, hyperparameters, top-k selection rule and threshold rule throughout, so
    the only thing that changes between groups is which columns the model may look at. The
    deltas are paired block bootstraps of all minus price_only and tension_only minus price_only,
    for PR-AUC, ROC-AUC and Brier score (for Brier, negative is better).
    """
    model_name = model_name or spec.ro_model
    label_name = label_name or spec.primary_label
    groups = feature_groups(feat_cols, spec)
    runs: dict[str, RollingOriginResult] = {}
    for g in GROUP_ORDER:
        cols = groups[g]
        if len(cols) < 2:
            if verbose:
                print(f"  [{spec.key} ablation] {g}: only {len(cols)} columns, skipped")
            continue
        # training OOF predictions are collected so every group gets the same per-window Platt
        # calibration as the headline model and the Brier skills are comparable across the table
        runs[g] = run_rolling_origin(frame, cols, label, windows, commodity=f"{spec.key}:{g}",
                                     label_name=label_name, model_name=model_name, params=params,
                                     top_k=min(top_k, len(cols)),
                                     threshold_rule=threshold_rule, collect_train_oof=True, seed=seed, verbose=False)
    if "price_only" not in runs:
        raise RuntimeError(f"{spec.key}: no price-only features to ablate against")
    out = {"model": model_name, "label": label_name, "threshold_rule": runs["all"].threshold_rule,
           "n_windows": int(len(runs["all"].windows)), "oow_months": int(len(runs["all"].labels)),
           "oow_positives": int(runs["all"].labels.sum()),
           "groups": {g: _group_metrics(r, len(groups[g])) for g, r in runs.items()}}
    base = runs["price_only"]
    for name, g in (("delta_all_vs_price", "all"), ("delta_tension_vs_price", "tension_only")):
        out[name] = _delta(runs[g], base, n_boot=n_boot, block=block, seed=seed) if g in runs else None
    if verbose:
        d = out["delta_all_vs_price"]["pr_auc"]
        print(f"  [{spec.key} ablation] " + "  ".join(
            f"{g}: n={m['n_features']} ROC={m['test_roc']:.3f} PR={m['test_pr']:.3f}" for g, m in out["groups"].items())
            + f" | d(PR) all-price {d['value']:+.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}]")
    return out


def ablation_rows(key: str, ablation: dict) -> list[dict]:
    """Long-format rows (one metric per row) for ``outputs/metrics/ablation_metrics.csv``."""
    rows = []
    for g, m in ablation.get("groups", {}).items():
        for metric in ("test_roc", "test_pr", "test_brier", "test_brier_skill"):
            rows.append({"commodity": key, "group": g, "n_features": m["n_features"], "metric": metric,
                         "value": m.get(metric), "ci95_lo": None, "ci95_hi": None,
                         "oow_months": ablation.get("oow_months"), "oow_positives": ablation.get("oow_positives"),
                         "model": ablation.get("model"), "label": ablation.get("label")})
    for name in ("delta_all_vs_price", "delta_tension_vs_price"):
        d = ablation.get(name) or {}
        for metric, v in d.items():
            rows.append({"commodity": key, "group": name, "n_features": None, "metric": f"delta_{metric}",
                         "value": v["value"], "ci95_lo": v["ci95"][0], "ci95_hi": v["ci95"][1],
                         "oow_months": ablation.get("oow_months"), "oow_positives": ablation.get("oow_positives"),
                         "model": ablation.get("model"), "label": ablation.get("label")})
    return rows


def write_ablation_csv(rows: list[dict], path: Path | None = None) -> Path:
    path = Path(path or (config.METRICS / ABLATION_CSV))
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["commodity", "group", "n_features", "metric", "value", "ci95_lo", "ci95_hi",
                                     "oow_months", "oow_positives", "model", "label"])
    df["n_features"] = df["n_features"].astype("Int64")     # the delta rows have no feature count
    df.to_csv(path, index=False)
    return path
