"""Executive summary and terminal summary rendered from the manifest (never hand-typed numbers)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from .. import config


def _pct(v, nd=1):
    return "n/a" if v is None else f"{v:.{nd}f}%"


def _num(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"


def executive_summary(manifest: dict) -> str:
    L = [f"# Executive Summary: TensionIndex commodity price shock pipeline", "",
         f"Generated: {datetime.now():%Y-%m-%d %H:%M} (pipeline {manifest.get('package_version')}, git {manifest.get('git_sha')})", "",
         "## Data", ""]
    for k, v in (manifest.get("data_vintages") or {}).items():
        L.append(f"- {k}: last month {v.get('last_month')}" + (f" ({v.get('updated_on')})" if v.get("updated_on") else ""))
    L += ["", f"Conflict-derived features are complete up to {manifest.get('feature_coverage_end')}; classifier probabilities after "
          "that month use forward-filled conflict features and are flagged.", "", "## Forecasting (walk-forward, expanding origin)", "",
          "| Commodity | ARIMA spec | h=1 MAPE ARIMA | DM p vs naive | h=1 MAPE month-end start | DM p vs naive | h=1 MAPE naive | 90% coverage (ARIMA / month-end) |",
          "|---|---|---|---|---|---|---|---|"]
    for key, c in manifest["commodities"].items():
        w = c["forecasting"].get("walkforward", {})
        L.append(f"| {c['display']} | {w.get('arima_model')} | {_pct(w.get('h1_mape_arima'))} | {_num(w.get('h1_dm_p_vs_naive'), 3)} | "
                 f"{_pct(w.get('h1_mape_month_end'))} | {_num(w.get('h1_dm_p_month_end'), 3)} | {_pct(w.get('h1_mape_naive'))} | "
                 f"{_num(w.get('h1_ci90_coverage'), 2)} / {_num(w.get('h1_ci90_coverage_month_end'), 2)} |")
    L += ["", "Reading: ARIMA has no significant skill over the no-change forecast, the standard result for monthly commodity "
          "prices. The month-end start (no-change from last month's closing daily price) is the stronger one-month-ahead "
          "forecast because the targets are monthly averages; its 90% band comes from its own past errors at each horizon.", "",
          "## Shock classifiers (out-of-window)", "",
          "| Commodity | Label | Model | Method | Months / positives | ROC-AUC [95% CI] | PR-AUC (base rate) | F1 | Threshold rule | Degenerate? |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for key, c in manifest["commodities"].items():
        cl = c["classifier"]; m = cl["metrics"]; ci = cl.get("ci95", {})
        roc_ci = ci.get("roc_auc", [None, None])
        L.append(f"| {c['display']} | {c['label']['rule']} | {cl['model']} | {cl['method']} | {cl.get('oow_months')} / {cl.get('oow_positives')} | "
                 f"{_num(m.get('test_roc'))} [{_num(roc_ci[0], 2)}, {_num(roc_ci[1], 2)}] | {_num(m.get('test_pr'))} ({_num(cl.get('base_rate'), 2)}) | "
                 f"{_num(m.get('test_f1'))} | {cl.get('threshold_rule')} | {'yes' if cl.get('degenerate_operating_point') else 'no'} |")
    g = manifest.get("granger", {})
    ex = g.get("exposure") or {}
    L += ["", "## Granger causality (stationary inputs, both directions, BH per commodity x channel x direction)", "",
          f"Tension index -> commodity: {len(g.get('survivors_default', []))} of {g.get('n_tests_default', 0) // 2} tests survive at "
          f"alpha={g.get('alpha')}. Commodity -> tension index: {len(g.get('survivors_reverse', []))}."]
    for s in g.get("survivors_default", []) + g.get("survivors_reverse", []):
        L.append(f"- {s['commodity']} ({s['direction']}): {s['label']} lag {s['lag']} ({s['channel']}), p_BH={s['p_bh']:.4f}")
    if ex:
        L += ["", f"Exposure-matched country risk (separate pre-specified family): risk -> commodity "
              f"{len(ex.get('survivors_x_to_y', []))} of {ex.get('n_tests_x_to_y')}, commodity -> risk "
              f"{len(ex.get('survivors_y_to_x', []))} of {ex.get('n_tests_y_to_x')}."]
        for s in ex.get("survivors_x_to_y", []) + ex.get("survivors_y_to_x", []):
            L.append(f"- {s['commodity']} ({s['direction']}): {s['label']} lag {s['lag']} ({s['channel']}), p_BH={s['p_bh']:.4f}")
    L += ["", "## Global Tension Index", ""]
    gt = manifest.get("gti", {})
    for name in ("global", "africa_long_run"):
        d = gt.get(name)
        if d:
            L.append(f"- {name}: {d.get('n_countries')} countries from {d.get('start')}, method {d.get('method')}, "
                     f"correlation with time {d.get('corr_time_gti'):.2f}, latest event-level {d.get('latest', {}).get('date')}: "
                     f"GTI {d.get('latest', {}).get('gti')}.")
    L += ["", "## Artifacts", "", "- outputs/metrics/metrics_manifest.json (single source of truth for every number above)",
          "- outputs/metrics/arima_forecasting_metrics_long.csv", "- outputs/metrics/granger_bh_results.csv",
          "- outputs/metrics/gti_live.json", "- outputs/predictions/all_commodities_predictions.csv (split and prob_source columns)",
          "- models/{brent,wheat,natgas}_bundle.json + pkl files"]
    return "\n".join(L) + "\n"


def write_reports(manifest: dict, reports_dir: Path = config.REPORTS) -> list[Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    p = reports_dir / "executive_summary.md"
    p.write_text(executive_summary(manifest))
    return [p]


def print_final_summary(manifest: dict) -> None:
    print("=" * 78)
    print("TENSIONINDEX PIPELINE SUMMARY")
    print("=" * 78)
    for key, c in manifest["commodities"].items():
        cl, w = c["classifier"], c["forecasting"].get("walkforward", {})
        print(f"{c['display']:22s} clf {cl['model']:<38s} ROC={_num(cl['metrics'].get('test_roc'))} PR={_num(cl['metrics'].get('test_pr'))} "
              f"({cl.get('oow_months')} m / {cl.get('oow_positives')} pos) | h1 MAPE month-end {_pct(w.get('h1_mape_month_end'))}, "
              f"ARIMA {_pct(w.get('h1_mape_arima'))}, naive {_pct(w.get('h1_mape_naive'))}")
    g = manifest.get("granger", {}); ex = g.get("exposure") or {}
    print(f"Granger (BH {g.get('alpha')}): tension -> commodity {len(g.get('survivors_default', []))}, commodity -> tension "
          f"{len(g.get('survivors_reverse', []))}; country exposure {len(ex.get('survivors_x_to_y', []))} / reverse {len(ex.get('survivors_y_to_x', []))}")
    gt = manifest.get("gti", {}).get("global") or {}
    print(f"GTI latest: {gt.get('latest')}  corr(time)={_num(gt.get('corr_time_gti'), 2)}")
    print("=" * 78)
