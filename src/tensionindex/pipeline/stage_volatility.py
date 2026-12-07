"""Volatility stage: does the tension channel help predict the conditional variance?

The mean forecast has no skill over a random walk on these series, so the honest question is
whether the conflict and disaster indices help with the *size* of the next monthly move. This
stage runs the expanding-origin variance walk-forward from
:mod:`tensionindex.forecasting.volatility` for every commodity, scores it, writes
``outputs/metrics/volatility_metrics_long.csv`` and records a manifest block whose headline is the
``har_tension`` minus ``har_price`` difference. It only reads ``ctx.price_series``,
``ctx.df_clean`` and ``ctx.frames``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..forecasting.volatility import (FAST_MODELS, MODEL_ORDER, log_returns, run_volatility,
                                      score_volatility, tension_exog_frame)
from ..logging_utils import log_msg, timer
from .context import PipelineContext

VOLATILITY_METRICS_FILE = "volatility_metrics_long.csv"
LONG_COLUMNS = ["commodity", "model", "horizon", "metric", "value", "n_forecasts", "test_start", "test_end"]
#: extra (already lagged) regressors only the gas model gets
NATGAS_EXOG = ("storage_lag1", "hh_vol_3m")
MANIFEST_MODEL_KEYS = ("qlike", "mse_var", "cov90", "cov50", "mean_width90", "crps", "log_score",
                       "dm_p_qlike_vs_constant", "dm_p_crps_vs_constant")


def _exog_for(ctx: PipelineContext, key: str) -> pd.DataFrame | None:
    """Lagged tension regressors for one commodity (gas also gets storage and Henry Hub vol)."""
    if ctx.df_clean is None:
        return None
    extra = ctx.frames.get("natgas") if key == "natgas" else None
    frame = tension_exog_frame(ctx.df_clean, extra=extra, extra_cols=NATGAS_EXOG if key == "natgas" else ())
    return frame if len(frame.columns) else None


# ---------------------------------------------------------------------------
def stage_volatility(ctx: PipelineContext) -> PipelineContext:
    """Walk-forward conditional-variance models for every commodity in ``ctx.run.commodities``."""
    fast = ctx.run.fast
    models = FAST_MODELS if fast else MODEL_ORDER
    n_boot = 200 if fast else 1000
    notes: dict[str, dict] = {}
    forecasts: dict[str, pd.DataFrame] = {}
    rows_all: list[pd.DataFrame] = []
    with timer("stage volatility"):
        for key in ctx.run.commodities:
            prices = ctx.price_series(key)
            returns = log_returns(prices)
            exog = _exog_for(ctx, key)
            frame, meta = run_volatility(returns, exog=exog, models=models)
            long_rows, summary = score_volatility(frame, n_boot=n_boot)
            first_origin = pd.Timestamp(frame["origin"].min())
            last_target = pd.Timestamp(frame["target_month"].max())
            summary["holdout"] = f"walkforward_vol_{first_origin:%Y}_{last_target:%Y}"
            summary["run_meta"] = meta
            summary["models_run"] = list(models)
            notes[key] = summary
            forecasts[key] = frame
            long_rows.insert(0, "commodity", key)
            rows_all.append(long_rows)

            best_q, best_c = summary.get("best_by_qlike"), summary.get("best_by_crps")
            cov_const = summary["models"].get("constant_variance", {}).get("cov90", float("nan"))
            cov_best = summary["models"].get(best_q, {}).get("cov90", float("nan"))
            tav = summary.get("tension_adds_value", {})
            log_msg(f"  {key} volatility: n={summary.get('n_forecasts')} "
                    f"{summary.get('test_start')}..{summary.get('test_end')} "
                    f"best_qlike={best_q} best_crps={best_c} "
                    f"cov90 constant={cov_const:.2f} best={cov_best:.2f} "
                    f"tension dqlike={tav.get('qlike_delta', float('nan')):+.4f} "
                    f"(p={tav.get('qlike_dm_p', float('nan')):.3f}) "
                    f"dcrps={tav.get('crps_delta', float('nan')):+.5f} "
                    f"(p={tav.get('crps_dm_p', float('nan')):.3f})")

        if rows_all:
            out = pd.concat(rows_all, ignore_index=True)
            for c in LONG_COLUMNS:
                if c not in out.columns:
                    out[c] = np.nan
            out = out[LONG_COLUMNS]
            config.METRICS.mkdir(parents=True, exist_ok=True)
            out.to_csv(config.METRICS / VOLATILITY_METRICS_FILE, index=False)
            log_msg(f"  wrote {VOLATILITY_METRICS_FILE} ({len(out)} rows)")
    ctx.notes["volatility"] = notes
    ctx.volatility_forecasts = forecasts          # attribute added dynamically (not a dataclass field)
    ctx.mark("volatility")
    return ctx


# ---------------------------------------------------------------------------
def volatility_manifest(ctx: PipelineContext) -> dict:
    """Manifest block: one entry per commodity, scores at horizon 1 only."""
    notes = ctx.notes.get("volatility") or {}
    out: dict[str, dict] = {}
    for key, s in notes.items():
        models = {name: {k: _f(m.get(k)) for k in MANIFEST_MODEL_KEYS} for name, m in s.get("models", {}).items()}
        block = {
            "holdout": s.get("holdout"),
            "test_start": s.get("test_start"),
            "test_end": s.get("test_end"),
            "n_forecasts": s.get("n_forecasts"),
            "models": models,
            "best_by_qlike": s.get("best_by_qlike"),
            "best_by_crps": s.get("best_by_crps"),
        }
        tav = s.get("tension_adds_value")
        if tav:
            block["tension_adds_value"] = {
                "qlike_delta": _f(tav.get("qlike_delta")), "qlike_dm_p": _f(tav.get("qlike_dm_p")),
                "crps_delta": _f(tav.get("crps_delta")), "crps_dm_p": _f(tav.get("crps_dm_p")),
                "qlike_delta_ci95": [_f(v) for v in tav.get("qlike_delta_ci95", [np.nan, np.nan])],
            }
        out[key] = block
    return out


def _f(v):
    if v is None:
        return None
    v = float(v)
    return None if not np.isfinite(v) else v


# ---------------------------------------------------------------------------
def fig_volatility(ctx: PipelineContext, reg=None):
    """Two figures: the realised moves against 90% bands, and the QLIKE and CRPS score bars."""
    import matplotlib.pyplot as plt

    from ..export import figures as figs

    reg = reg if reg is not None else figs.REGISTRY
    forecasts = getattr(ctx, "volatility_forecasts", None) or {}
    notes = ctx.notes.get("volatility") or {}
    keys = [k for k in config.COMMODITY_KEYS if k in forecasts]
    if not keys:
        return

    # --- realised |r| against the constant-variance and best-model 90% bands -----------------
    fig, axes = plt.subplots(len(keys), 1, figsize=(14, 4.2 * len(keys)), squeeze=False)
    for ax, key in zip(axes[:, 0], keys):
        spec = config.COMMODITIES[key]
        s = notes.get(key, {})
        best = s.get("best_by_qlike") or "constant_variance"
        f = forecasts[key]
        fb = f[f.model == best].sort_values("target_month")
        fc = f[f.model == "constant_variance"].sort_values("target_month")
        ax.fill_between(fb["target_month"], 0, fb["hi90"], color=spec.color, alpha=0.18,
                        label=f"{best} 90% band")
        ax.plot(fb["target_month"], fb["hi90"], color=spec.color, linewidth=1.8)
        ax.plot(fc["target_month"], fc["hi90"], color="#2c3e50", linewidth=1.4, linestyle="--",
                label="constant_variance 90% band")
        ax.plot(fb["target_month"], fb["r"].abs(), color="#7f8c8d", linewidth=1.2, label="|log return|")
        over = fb[fb["r"].abs() > fb["hi90"]]
        ax.scatter(over["target_month"], over["r"].abs(), color="black", s=22, zorder=5,
                   label=f"outside the band ({len(over)})")
        cov_b = s.get("models", {}).get(best, {}).get("cov90", float("nan"))
        cov_c = s.get("models", {}).get("constant_variance", {}).get("cov90", float("nan"))
        ax.set_title(f"{spec.display}: 90% return band, coverage {best} {cov_b:.0%} vs constant {cov_c:.0%}",
                     fontweight="bold")
        ax.set_ylabel("|monthly log return|")
        ax.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    reg.save(fig, "fig_volatility_forecasts",
             "Realised absolute monthly log returns against the constant-variance and best-model 90% bands",
             category="shared")

    # --- score bars -------------------------------------------------------------------------
    fig, axes = plt.subplots(len(keys), 2, figsize=(14, 3.6 * len(keys)), squeeze=False)
    for row, key in enumerate(keys):
        spec = config.COMMODITIES[key]
        mods = notes.get(key, {}).get("models", {})
        names = [m for m in MODEL_ORDER if m in mods]
        for col, metric, label, fmt in ((0, "qlike", "QLIKE", "%.3f"), (1, "crps", "CRPS", "%.4f")):
            ax = axes[row, col]
            vals = np.array([float(mods[m].get(metric, np.nan)) for m in names])
            if not len(vals) or not np.isfinite(vals).any():
                continue
            best = names[int(np.nanargmin(vals))]
            colors = [spec.color if m == best else "#bdc3c7" for m in names]
            bars = ax.bar(range(len(names)), vals, color=colors)
            lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
            pad = max(hi - lo, abs(hi) * 1e-3) * 0.35
            ax.set_ylim(lo - pad, hi + pad)               # zoomed: the differences are small
            ax.bar_label(bars, fmt=fmt, fontsize=9, padding=2)
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names, rotation=30, ha="right")
            ax.set_title(f"{spec.display}: {label} (lower is better, axis zoomed)", fontweight="bold")
            base = mods.get("constant_variance", {}).get(metric)
            if base is not None and np.isfinite(float(base)):
                ax.axhline(float(base), color="#2c3e50", linewidth=1.2, linestyle="--",
                           label="constant_variance")
                ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    reg.save(fig, "fig_volatility_scores", "QLIKE and CRPS of every conditional-variance model, per commodity",
             category="shared")
