"""Figure registry and the figures the report and dashboard use.

Display inside Jupyter is automatic; under the CLI figures are only written. All figures are
pure functions of the ``PipelineContext``.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

from .. import config  # noqa: E402

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12, "xtick.labelsize": 11,
                     "ytick.labelsize": 11, "legend.fontsize": 11, "figure.titlesize": 14, "figure.dpi": 100})
FIGSIZE = (14, 7)
DPI = 200


class FigureRegistry:
    def __init__(self, figures_dir: Path = config.FIGURES):
        self.dir = Path(figures_dir)
        self.manifest: list[dict] = []
        try:
            from IPython import get_ipython
            self.display = get_ipython() is not None
        except Exception:
            self.display = False

    def save(self, fig, name: str, description: str = "", *, category: str = "shared", dpi: int = DPI) -> str:
        cat_dir = self.dir / category
        cat_dir.mkdir(parents=True, exist_ok=True)
        p = cat_dir / f"{name}.png"
        fig.savefig(p, dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        self.manifest.append({"name": name, "description": description, "path": str(p), "category": category})
        if self.display:
            from IPython.display import Image, display
            display(Image(filename=str(p), width=900))
        return str(p)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.manifest)


REGISTRY = FigureRegistry()


def gauge_chart(value: float, title: str, filename: str, low_color="#2ecc71", high_color="#e74c3c", registry=REGISTRY):
    value = float(np.clip(value, 0, 1))
    fig, ax = plt.subplots(figsize=(6, 4), subplot_kw={"aspect": "equal"})
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-0.2, 1.2); ax.axis("off")
    angles = np.linspace(np.pi, 0, 100)
    ax.plot(np.cos(angles), np.sin(angles), color="#ecf0f1", linewidth=20, solid_capstyle="round")
    angles_val = np.linspace(np.pi, np.pi * (1 - value), 100)
    ax.plot(np.cos(angles_val), np.sin(angles_val), color=high_color if value > 0.5 else low_color, linewidth=20, solid_capstyle="round")
    ax.annotate(f"{value * 100:.0f}%", xy=(0, 0.15), fontsize=22, fontweight="bold", ha="center", va="center", color="#2c3e50")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10, color="#2c3e50")
    fig.patch.set_facecolor("white")
    return registry.save(fig, filename, title, category="dashboard")


# ---------------------------------------------------------------------------
def fig_data_coverage(ctx, reg=REGISTRY):
    cov = ctx.raw.get("acled_coverage")
    if cov is None:
        return
    fig, ax1 = plt.subplots(figsize=FIGSIZE)
    ax1.bar(cov.index, cov["countries"], color="#95a5a6", alpha=0.6, label="ACLED countries covered")
    ax1.set_ylabel("Countries with any ACLED event")
    ax2 = ax1.twinx()
    ax2.plot(cov.index, cov["events"] / 1000, color="#c0392b", linewidth=2, label="Events (thousands)")
    ax2.plot(cov.index, cov["fatalities"] / 1000, color="#2c3e50", linewidth=2, linestyle="--", label="Fatalities (thousands)")
    ax2.set_ylabel("Thousands per year")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left")
    ax1.set_title("ACLED coverage growth: why a global event count is a dataset artefact", fontweight="bold")
    reg.save(fig, "fig_03_dataset_coverage_timeline", "ACLED countries, events and fatalities per year", category="shared")


def fig_prices(ctx, reg=REGISTRY):
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=False)
    for ax, key in zip(axes, config.COMMODITY_KEYS):
        spec = config.COMMODITIES[key]
        f = ctx.frames[key]
        ax.plot(f["month"], f["price"], color=spec.color, linewidth=1.6)
        sh = f[f[spec.primary_label] == 1]
        ax.scatter(sh["month"], sh["price"], color="black", s=18, zorder=5, label=f"shock month ({spec.label.describe()})")
        ax.set_title(f"{spec.display} ({spec.unit})", fontweight="bold"); ax.legend(loc="upper left")
    fig.tight_layout()
    reg.save(fig, "fig_04_price_timelines", "Monthly prices with shock months marked", category="shared")


def fig_arima(ctx, reg=REGISTRY):
    fx = ctx.forecasting
    if fx is None:
        return
    fig, axes = plt.subplots(3, 1, figsize=(14, 13))
    for ax, key in zip(axes, config.COMMODITY_KEYS):
        spec = config.COMMODITIES[key]
        wf = fx[(fx.commodity == key) & fx.holdout.str.startswith("walkforward") & (fx.metric == "mape")]
        if len(wf):
            piv = wf.pivot_table(index="horizon", columns="model", values="value")
            order = [c for c in piv.columns if c.startswith("ARIMA(") or c.startswith("SARIMA(")] + \
                    [c for c in piv.columns if c.startswith("ARIMAX") or c.startswith("SARIMAX")] + \
                    ["random_walk", "naive", "drift", "seasonal_naive"]
            piv = piv[[c for c in order if c in piv.columns]]
            piv.plot(kind="bar", ax=ax, width=0.8, colormap="viridis")
            ax.set_title(f"{spec.display}: walk-forward MAPE by horizon", fontweight="bold")
            ax.set_xlabel("horizon (months ahead)"); ax.set_ylabel("MAPE %"); ax.legend(fontsize=8, ncol=2)
            ax.set_yscale("log")
    fig.suptitle("ARIMA against the naive, drift, seasonal-naive and random-walk baselines (expanding origin)", fontweight="bold")
    fig.tight_layout()
    reg.save(fig, "fig_arima_forecasts", "Walk-forward per-horizon MAPE with baselines", category="shared")

    # rolling one-step path
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    for ax, key in zip(axes, config.COMMODITY_KEYS):
        spec = config.COMMODITIES[key]
        wf = ctx.walkforward.get(key)
        if wf is None:
            continue
        a = wf[(wf.horizon == 1) & (wf.model_family == "arima")]
        ax.plot(a["target_month"], a["actual"], color="#27ae60", linewidth=2, label="actual")
        ax.plot(a["target_month"], a["point"], color=spec.color, linewidth=1.5, linestyle="--", label=f"{a['model'].iloc[0]} 1-step")
        ax.fill_between(a["target_month"], a["lo"], a["hi"], color=spec.color, alpha=0.15, label="90% CI")
        ax.set_title(f"{spec.display}: rolling one-step-ahead forecasts (expanding origin, annual refit)", fontweight="bold"); ax.legend(fontsize=9)
    fig.tight_layout()
    reg.save(fig, "fig_arima_walkforward_h1", "Rolling one-step-ahead ARIMA forecasts vs actual", category="shared")


def fig_granger(ctx, reg=REGISTRY):
    g = ctx.granger
    if g is None or g.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    for row, direction in enumerate(("x_to_y", "y_to_x")):
        for col, channel in enumerate(("Channel 1 (returns)", "Channel 2 (volatility)")):
            ax = axes[row, col]
            sub = g[(g.spec == "default") & (g.direction == direction) & (g.channel == channel)]
            if sub.empty:
                ax.axis("off"); continue
            sub = sub.assign(rowlab=sub["commodity"] + " | " + sub["label"])
            piv = sub.pivot_table(index="rowlab", columns="lag", values="p_value")
            rej = sub.pivot_table(index="rowlab", columns="lag", values="fdr_reject", aggfunc="max")
            sns.heatmap(piv, ax=ax, cmap="RdYlGn_r", vmin=0, vmax=0.2, annot=True, fmt=".3f", linewidths=0.5, cbar=col == 1)
            for i_r, ridx in enumerate(piv.index):
                for i_c, cidx in enumerate(piv.columns):
                    if bool(rej.loc[ridx, cidx]):
                        ax.add_patch(plt.Rectangle((i_c, i_r), 1, 1, fill=False, edgecolor="royalblue", linewidth=2.5))
            title = "tension index -> commodity" if direction == "x_to_y" else "commodity -> tension index"
            ax.set_title(f"{channel}, {title}", fontweight="bold"); ax.set_xlabel("lag"); ax.set_ylabel("")
    fig.suptitle(f"Granger p-values (blue = survives per-commodity BH at alpha={config.GRANGER_ALPHA})", fontweight="bold")
    fig.tight_layout()
    reg.save(fig, "fig_granger_bh_heatmap", "Granger p-values on stationary inputs, both directions", category="shared")


def fig_gti(ctx, reg=REGISTRY):
    if ctx.gti is None:
        return
    series = {n: pd.read_csv(config.METRICS / f"gti_{n}.csv", parse_dates=["date"]) for n in ("global", "africa_long_run")
              if (config.METRICS / f"gti_{n}.csv").exists()}
    style = {"global": dict(color="#8e44ad", linewidth=1.8, label=f"Global Tension Index ({len(config.ACLED_GLOBAL_COUNTRIES)} countries, from 2018)"),
             "africa_long_run": dict(color="#9a9a9a", linewidth=1.2, label=f"Africa long-run index ({len(config.ACLED_STABLE_COUNTRIES)} countries, from 2003)")}
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for name, s in series.items():
        est = s["estimated"].fillna(False).astype(bool) if "estimated" in s else pd.Series(False, index=s.index)
        ax.plot(s.loc[~est, "date"], s.loc[~est, "gti"], **style[name])
        if est.any():
            seg = s[est | est.shift(-1, fill_value=False)]       # estimated months plus the last event-level one
            ax.plot(seg["date"], seg["gti"], color=style[name]["color"], linewidth=style[name]["linewidth"], linestyle="--",
                    label="estimated from ACLED monthly aggregates" if name == "global" else None)
    ax.axhline(100, color="#555555", linewidth=0.8, linestyle=":")
    ax.set_title("Global Tension Index and Africa long-run index", fontweight="bold")
    ax.set_ylabel("index (sub-scores: 100 = top of each series' reference range)"); ax.legend()
    reg.save(fig, "fig_42_gti_timeline", "GTI timeline: global from 2018, Africa long-run from 2003", category="shared")
    new = series.get("global")
    if new is not None:
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        axes[0].fill_between(new["date"], new["conflict_sub"], color="#e74c3c", alpha=0.7, label="conflict sub-score")
        axes[1].fill_between(new["date"], new["climate_sub"], color="#3498db", alpha=0.7, label="disaster sub-score")
        for ax in axes:
            ax.legend()
        fig.suptitle("Global Tension Index sub-scores", fontweight="bold"); fig.tight_layout()
        reg.save(fig, "fig_43_gti_subscores", "Global Tension Index sub-scores", category="shared")


def fig_classifier(ctx, key: str, reg=REGISTRY):
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

    cr = ctx.results.get(key)
    if cr is None:
        return
    spec = config.COMMODITIES[key]
    y, p, thr = cr.oow_labels, cr.oow_probs, cr.oow_thresholds
    pred = (p >= thr).astype(int)
    m = cr.metrics
    cat = key
    fpr, tpr, _ = roc_curve(y, p); prc, rcc, _ = precision_recall_curve(y, p)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(fpr, tpr, color=spec.color, linewidth=2, label=f"ROC AUC={m['test_roc']:.3f} [{m.get('test_roc_auc_lo', np.nan):.2f}, {m.get('test_roc_auc_hi', np.nan):.2f}]")
    axes[0].plot([0, 1], [0, 1], "k--"); axes[0].set_title(f"{spec.display}: ROC ({cr.method}, {m.get('oow_months')} months, {m.get('oow_positives')} positives)", fontweight="bold")
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR"); axes[0].legend()
    axes[1].plot(rcc, prc, color=spec.color, linewidth=2, label=f"PR AUC={m['test_pr']:.3f}")
    axes[1].axhline(y.mean(), color="grey", linestyle=":", label=f"base rate {y.mean():.2f}")
    axes[1].set_title("Precision-Recall", fontweight="bold"); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].legend()
    fig.tight_layout(); reg.save(fig, f"fig_{key}_roc_pr", f"{spec.display} ROC and PR (out-of-window)", category=cat)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(confusion_matrix(y, pred), annot=True, fmt="d", cmap="Blues", ax=ax, xticklabels=["No Shock", "Shock"], yticklabels=["No Shock", "Shock"])
    ax.set_title(f"{spec.display}: confusion matrix (thr~{np.median(thr):.2f}, {cr.threshold_rule})", fontweight="bold")
    ax.set_ylabel("Actual"); ax.set_xlabel("Predicted"); fig.tight_layout()
    reg.save(fig, f"fig_{key}_confusion", f"{spec.display} confusion matrix", category=cat)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    months = cr.oow_months
    ax.fill_between(months, p, alpha=0.3, color=spec.color); ax.plot(months, p, color=spec.color, linewidth=1.5, label="P(shock) out-of-window")
    ax.plot(months, thr, color="black", linestyle="--", linewidth=1, label="threshold (per window)")
    ax.scatter(months[y == 1], np.full(int(y.sum()), 1.02), color="red", marker="v", s=55, zorder=5, label="actual shock month")
    ax.set_ylim(0, 1.1); ax.set_title(f"{spec.display}: out-of-window shock probabilities", fontweight="bold"); ax.legend(loc="upper left")
    reg.save(fig, f"fig_{key}_oow_probabilities", f"{spec.display} out-of-window probabilities", category=cat)

    if cr.windows is not None and "roc" in cr.windows:
        w = cr.windows.dropna(subset=["roc"])
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar([f"W{int(i)} {t}" for i, t in zip(w["window"], w["tag"])], w["roc"], color=spec.color, alpha=0.85)
        ax.axhline(0.5, color="black", linestyle="--", linewidth=1, label="no skill")
        for i, (v, n) in enumerate(zip(w["roc"], w["n_pos"])):
            ax.text(i, v + 0.02, f"{v:.2f}\n({int(n)} pos)", ha="center", fontsize=9)
        ax.set_ylim(0, 1.1); ax.set_ylabel("ROC-AUC"); ax.tick_params(axis="x", labelsize=8); ax.legend()
        ax.set_title(f"{spec.display}: per-window ROC-AUC (expanding training window)", fontweight="bold")
        fig.tight_layout(); reg.save(fig, f"fig_rolling_origin_{key}", f"{spec.display} per-window ROC", category=cat)

    try:
        nb = min(8, max(2, int(y.sum())))
        fp, mp = calibration_curve(y, p, n_bins=nb, strategy="quantile")
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(mp, fp, "o-", color=spec.color, label="out-of-window"); ax.plot([0, 1], [0, 1], "k--", label="perfect")
        cal_tag = " (Platt on training OOF)" if getattr(cr, "calibrator", None) is not None else ""
        ax.set_title(f"{spec.display}: calibration{cal_tag}", fontweight="bold"); ax.set_xlabel("mean predicted"); ax.set_ylabel("fraction positive"); ax.legend()
        fig.tight_layout(); reg.save(fig, f"fig_{key}_calibration", f"{spec.display} calibration", category=cat)
    except Exception:
        pass

    if cr.shap_importance is not None and len(cr.shap_importance):
        fig, ax = plt.subplots(figsize=(10, 7))
        cr.shap_importance.head(15).iloc[::-1].plot(kind="barh", ax=ax, color=spec.color)
        ax.set_title(f"{spec.display}: mean |SHAP| on out-of-window rows", fontweight="bold"); ax.set_xlabel("mean |SHAP value|")
        fig.tight_layout(); reg.save(fig, f"fig_{key}_shap_importance", f"{spec.display} SHAP importance (OOW)", category=cat)
    if cr.perm_importance is not None and len(cr.perm_importance):
        pi = cr.perm_importance.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(pi["feature"], pi["importance_mean"], xerr=pi["importance_std"], color="#e67e22")
        ax.set_title(f"{spec.display}: permutation importance (PR-AUC drop, out-of-window rows)", fontweight="bold")
        fig.tight_layout(); reg.save(fig, f"fig_{key}_permutation_importance", f"{spec.display} permutation importance (OOW)", category=cat)


def fig_cross_commodity(ctx, reg=REGISTRY):
    if not ctx.results:
        return
    metrics = [("test_roc", "ROC-AUC", "roc_auc"), ("test_pr", "PR-AUC", "pr_auc"), ("test_f1", "F1", "f1"),
               ("test_prec", "Precision", "precision"), ("test_rec", "Recall", "recall")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 5))
    for ax, (col, lbl, cik) in zip(axes, metrics):
        names, vals, los, his, cols = [], [], [], [], []
        for key, cr in ctx.results.items():
            m = cr.metrics
            names.append(key); vals.append(m.get(col, np.nan)); cols.append(config.COLORS[key])
            los.append(m.get(f"test_{cik}_lo", np.nan)); his.append(m.get(f"test_{cik}_hi", np.nan))
        vals, los, his = np.array(vals, float), np.array(los, float), np.array(his, float)
        err = np.vstack([np.clip(vals - los, 0, None), np.clip(his - vals, 0, None)])
        ax.bar(names, vals, color=cols, alpha=0.85, yerr=np.nan_to_num(err), capsize=4)
        if col in ("test_pr", "test_prec"):
            for i, key in enumerate(ctx.results):
                ax.hlines(ctx.results[key].metrics.get("base_rate", np.nan), i - 0.4, i + 0.4, color="black", linestyle=":", linewidth=1.2)
        ax.set_title(lbl, fontweight="bold"); ax.set_ylim(0, 1.15)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.03, f"{v:.3f}", ha="center", fontsize=10)
    fig.suptitle("Out-of-window classifier metrics with 95% block-bootstrap CIs (dotted = base rate)", fontweight="bold")
    fig.tight_layout()
    reg.save(fig, "fig_mc_03_metrics_comparison", "Cross-commodity metrics with CIs", category="shared")

    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    for ax, (key, cr) in zip(axes, ctx.results.items()):
        spec = config.COMMODITIES[key]
        ax.fill_between(cr.oow_months, cr.oow_probs, alpha=0.3, color=spec.color)
        ax.plot(cr.oow_months, cr.oow_probs, color=spec.color, linewidth=1.4, label="P(shock), out-of-window")
        ax.plot(cr.oow_months, cr.oow_thresholds, color="black", linestyle="--", linewidth=1, label="threshold")
        sh = cr.oow_labels == 1
        ax.scatter(cr.oow_months[sh], np.full(int(sh.sum()), 1.02), color="red", marker="v", s=45, label="actual shock")
        ax.set_ylim(0, 1.1); ax.set_title(f"{spec.display} ({cr.model_name})", fontweight="bold"); ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    reg.save(fig, "fig_mc_02_shock_probabilities", "Out-of-window shock probabilities, all commodities", category="shared")


def fig_dashboard(ctx, reg=REGISTRY):
    for key, cr in ctx.results.items():
        gauge_chart(float(cr.full_probs[-1]), f"{config.COMMODITIES[key].display} shock probability", f"dashboard_{key}_gauge", registry=reg)
    if "brent" in ctx.results:
        gauge_chart(float(ctx.results["brent"].full_probs[-1]), "Shock Probability", "dashboard_shock_probability_gauge", registry=reg)
    if ctx.gti is not None and len(ctx.gti):
        gauge_chart(float(min(ctx.gti["gti"].iloc[-1], 100) / 100.0), "Global Tension Index", "dashboard_gti_gauge", registry=reg)


def make_all(ctx, reg=REGISTRY) -> pd.DataFrame:
    from ..pipeline.stage_volatility import fig_volatility
    for fn in (fig_data_coverage, fig_prices, fig_arima, fig_granger, fig_gti, fig_cross_commodity, fig_dashboard, fig_volatility):
        try:
            fn(ctx, reg)
        except Exception as e:  # noqa: BLE001
            print(f"  figure {fn.__name__} failed: {type(e).__name__}: {e}")
    for key in ctx.results:
        try:
            fig_classifier(ctx, key, reg)
        except Exception as e:  # noqa: BLE001
            print(f"  figure classifier {key} failed: {type(e).__name__}: {e}")
    mf = reg.to_frame()
    if len(mf):
        mf.to_csv(config.METRICS / "figures_manifest.csv", index=False)
    return mf
