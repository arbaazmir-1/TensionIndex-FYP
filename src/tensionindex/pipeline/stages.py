"""Stage functions: each takes and returns a ``PipelineContext``.

DAG: data -> features -> hpo -> {forecast, forecast_live, granger, gti, classify} -> export -> serve_data
"""
from __future__ import annotations

import json
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from ..data import acled as acled_mod
from ..data import emdat as emdat_mod
from ..data import exogenous as exog_mod
from ..data import natgas_extra as ng_mod
from ..data import prices as prices_mod
from ..data import wheat_extra as wh_mod
from ..data.merge import assemble_commodity_frame, build_base_frame, make_df_clean
from ..features.columns import is_realtime_unavailable
from ..features.extra import natgas_extra_features
from ..features.price import month_end_block
from ..logging_utils import log_msg, timer
from .context import PipelineContext, dump_json
from .stage_volatility import stage_volatility


def _vintage(path: Path, last_month) -> dict:
    p = Path(path)
    return {
        "file": p.name,
        "mtime": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d") if p.exists() else None,
        "last_month": None if last_month is None or pd.isna(last_month) else pd.Timestamp(last_month).strftime("%Y-%m-01"),
    }


# ---------------------------------------------------------------------------
def stage_data(ctx: PipelineContext) -> PipelineContext:
    with timer("stage data"):
        events = acled_mod.load_acled()
        ctx.raw["acled_monthly"] = acled_mod.monthly_acled(events, drop_partial_last_month=True)
        ctx.raw["acled_coverage_end"] = ctx.raw["acled_monthly"]["month"].max()
        ctx.raw["acled_coverage"] = acled_mod.coverage_by_year(events)
        ctx.vintages["acled"] = {**_vintage(config.ACLED_FILES[-1], ctx.raw["acled_coverage_end"]),
                                 "last_event": str(events["event_date"].max().date())}
        del events

        emdat = emdat_mod.load_emdat()
        ctx.raw["emdat_monthly"] = emdat_mod.monthly_emdat(emdat)
        ctx.vintages["emdat"] = _vintage(config.EMDAT_FILE, ctx.raw["emdat_monthly"]["month"].max())

        ctx.raw["brent_monthly"] = prices_mod.load_brent_monthly()
        ctx.vintages["fred_brent"] = _vintage(config.FRED_BRENT_FILE, ctx.raw["brent_monthly"].index.max())

        pink = prices_mod.load_pink_sheet()
        ctx.raw["pink"] = pink
        ctx.vintages["pink_sheet"] = {**_vintage(config.PINK_SHEET_FILE, pink["month"].max()),
                                      "updated_on": prices_mod.pink_sheet_updated_on()}
        if "brent_wb" in pink.columns:
            j = pd.DataFrame({"fred": ctx.raw["brent_monthly"]}).join(pink.set_index("month")["brent_wb"], how="inner").dropna()
            j = j[j.index >= "2015-01-01"]
            ctx.notes["brent_wb_vs_fred"] = {"n": int(len(j)), "corr": float(j["fred"].corr(j["brent_wb"])),
                                             "mean_abs_diff": float((j["fred"] - j["brent_wb"]).abs().mean()),
                                             "max_abs_diff": float((j["fred"] - j["brent_wb"]).abs().max())}

        ctx.raw["daily"] = {}
        for key, spec in config.COMMODITIES.items():
            path = config.DATA_RAW / spec.daily_file if spec.daily_file else None
            if path is not None and path.exists():
                ctx.raw["daily"][key] = prices_mod.load_fred_daily(path, ffill=False)
                ctx.vintages[f"daily.{key}"] = _vintage(path, ctx.raw["daily"][key].index.max())
            elif path is not None:
                ctx.data_errors[f"daily.{key}"] = f"{path.name} missing: month-end features unavailable"

        ctx.raw["henry_hub"] = prices_mod.load_henry_hub()
        try:
            ctx.raw["eu_storage"] = ng_mod.load_eu_storage(refresh=ctx.run.refresh_gie)
        except Exception as e:  # noqa: BLE001
            ctx.data_errors["eu_storage"] = f"{type(e).__name__}: {e}"
            ctx.raw["eu_storage"] = None
        try:
            ctx.raw["wheat_extra"] = wh_mod.load_wheat_extra()
        except Exception as e:  # noqa: BLE001
            ctx.data_errors["wheat_extra"] = f"{type(e).__name__}: {e}"
            ctx.raw["wheat_extra"] = None

        exog, errors = exog_mod.load_all_exogenous()
        ctx.raw["exog"] = exog
        ctx.data_errors.update({f"exog.{k}": v for k, v in errors.items()})
        for name, obj in exog.items():
            ctx.vintages[f"exog.{name}"] = {"last_month": pd.Timestamp(obj.index.max()).strftime("%Y-%m-01")}
        for k, v in ctx.data_errors.items():
            log_msg(f"  [data] {k}: {v}")
    ctx.mark("data")
    return ctx


def stage_features(ctx: PipelineContext) -> PipelineContext:
    keep = lambda cols: [c for c in cols if not is_realtime_unavailable(c)]     # noqa: E731
    me = {k: month_end_block(d) for k, d in ctx.raw.get("daily", {}).items()}
    with timer("stage features"):
        base, thr = build_base_frame(ctx.raw["brent_monthly"], ctx.raw["acled_monthly"], ctx.raw["emdat_monthly"],
                                     ctx.raw["exog"], month_end=me.get("brent"))
        ctx.base_frame = base
        ctx.df_clean, ctx.feature_cols_all = make_df_clean(base)
        ctx.feature_cols_all = keep(ctx.feature_cols_all)
        ctx.frames["brent"] = ctx.df_clean
        ctx.feat_cols["brent"] = ctx.feature_cols_all
        ctx.label_thresholds["brent"] = thr
        log_msg(f"  brent: {len(ctx.df_clean)} rows, {len(ctx.feature_cols_all)} features, "
                f"{ctx.df_clean['month'].min():%Y-%m} -> {ctx.df_clean['month'].max():%Y-%m}")
        extras = {"wheat": ctx.raw.get("wheat_extra"),
                  "natgas": natgas_extra_features(ctx.raw["henry_hub"], ctx.raw.get("eu_storage"))}
        for key in ("wheat", "natgas"):
            spec = config.COMMODITIES[key]
            frame, cols, thr = assemble_commodity_frame(spec, ctx.raw["pink"], ctx.df_clean, extras[key],
                                                        month_end=me.get(key))
            ctx.frames[key], ctx.feat_cols[key], ctx.label_thresholds[key] = frame, keep(cols), thr
            log_msg(f"  {key}: {len(frame)} rows, {len(cols)} features, "
                    f"{frame['month'].min():%Y-%m} -> {frame['month'].max():%Y-%m}")
        # conflict-derived features are only complete up to ACLED's last full month
        ctx.notes["feature_coverage_end"] = pd.Timestamp(ctx.raw["acled_coverage_end"]).strftime("%Y-%m-01")
    ctx.mark("features")
    return ctx


# ---------------------------------------------------------------------------
def stage_forecast(ctx: PipelineContext) -> PipelineContext:
    from ..forecasting.arima import spec_label
    from ..forecasting.arimax import exog_frame_for
    from ..forecasting.baselines import insample_naive_mae
    from ..forecasting.evaluation import score_forecasts
    from ..forecasting.static_holdout import HOLDOUT_FIXED, HOLDOUT_LAST12, static_holdout
    from ..forecasting.walkforward import walk_forward_arima, walk_forward_baselines, walk_forward_month_end
    from ..forecasting.arima import RANDOM_WALK

    fast = ctx.run.fast
    rows_all = []
    ctx.notes.setdefault("forecast", {})
    with timer("stage forecast"):
        for key in ctx.run.commodities:
            spec_c = config.COMMODITIES[key]
            prices = ctx.price_series(key)
            exog = exog_frame_for(spec_c.arimax_exog, ctx.df_clean)
            info_by_mode = {}
            for mode in (HOLDOUT_FIXED, HOLDOUT_LAST12):
                rows, info = static_holdout(prices, mode, fast=fast,
                                            exog=exog if mode == HOLDOUT_FIXED else None, exog_names=spec_c.arimax_exog)
                for r in rows:
                    r["commodity"] = key
                rows_all += rows
                info_by_mode[mode] = info

            # walk-forward, expanding origin, per horizon
            wf_b = walk_forward_baselines(prices)
            wf_a, meta = walk_forward_arima(prices, spec=None, model_name="arima", fast=fast)
            arima_name = spec_label(meta["spec"])
            wf_a["model"] = arima_name
            wf_rw, _ = walk_forward_arima(prices, spec=RANDOM_WALK, model_name="random_walk")
            wf_x, meta_x = walk_forward_arima(prices, spec=meta["spec"], model_name="arimax", exog=exog)
            wf_x["model"] = arima_name.replace("ARIMA", "ARIMAX")
            parts = [wf_b, wf_a, wf_rw, wf_x]
            if key in ctx.raw.get("daily", {}):   # no-change from the last daily close
                parts.append(walk_forward_month_end(prices, month_end_block(ctx.raw["daily"][key]).set_index("month")["me_gap_last"]))
            wf = pd.concat(parts, ignore_index=True)
            fam = {**{m: "baseline" for m in wf_b.model.unique()}, arima_name: "arima", "random_walk": "random_walk",
                   wf_x.model.iloc[0]: "arimax", "month_end": "month_end"}
            wf["model_family"] = wf["model"].map(fam)
            ctx.walkforward[key] = wf
            first_origin = wf["origin"].min()
            scale = insample_naive_mae(prices[prices.index <= first_origin].values)
            sc = score_forecasts(wf, scale)
            holdout = f"walkforward_{first_origin:%Y}_{wf['target_month'].max():%Y}"
            for _, r in sc.iterrows():
                rows_all.append(dict(commodity=key, model=r["model"], model_family=fam.get(r["model"], "?"), holdout=holdout,
                                     horizon=int(r["horizon"]), metric=r["metric"], value=float(r["value"]),
                                     n_train=int((prices.index <= first_origin).sum()), train_end=first_origin.strftime("%Y-%m-%d"),
                                     test_start=(first_origin + pd.DateOffset(months=1)).strftime("%Y-%m-%d"),
                                     test_end=wf["target_month"].max().strftime("%Y-%m-%d"),
                                     converged=bool(meta["n_nonconverged"] == 0),
                                     log_space=fam.get(r["model"]) not in ("baseline", "month_end"),
                                     point_type="median" if fam.get(r["model"]) not in ("baseline", "month_end") else "point",
                                     conditional_exog=bool(fam.get(r["model"]) == "arimax" and r["horizon"] > 1)))
            h1 = sc[(sc.horizon == 1) & (sc.metric == "mape")].set_index("model")["value"]
            log_msg(f"  {key} walk-forward h=1 MAPE: " + ", ".join(f"{m}={v:.1f}%" for m, v in h1.items()))
            ctx.notes["forecast"][key] = {
                "fixed_spec": info_by_mode[HOLDOUT_FIXED].get("spec"), "last12_spec": info_by_mode[HOLDOUT_LAST12].get("spec"),
                "walkforward_spec": meta["spec"], "walkforward_refits": meta["refits"],
                "walkforward_nonconverged": meta["n_nonconverged"], "arimax_fixed_converged": info_by_mode[HOLDOUT_FIXED].get("arimax_converged"),
                "holdout_walkforward": holdout, "static_paths": {m: info_by_mode[m].get("forecast_path") for m in info_by_mode},
                "train_paths": {m: info_by_mode[m].get("train_path") for m in info_by_mode},
            }

        cols = ["commodity", "model_family", "model", "holdout", "horizon", "metric", "value", "n_train", "train_end",
                "test_start", "test_end", "converged", "log_space", "point_type", "conditional_exog", "aic", "exog_vars"]
        fx = pd.DataFrame(rows_all)
        for c in cols:
            if c not in fx.columns:
                fx[c] = np.nan
        fx["schema_version"] = 2
        ctx.forecasting = fx[cols + ["schema_version"]]
        config.METRICS.mkdir(parents=True, exist_ok=True)
        ctx.forecasting.to_csv(config.METRICS / "arima_forecasting_metrics_long.csv", index=False)
    ctx.mark("forecast")
    return ctx


def stage_forecast_live(ctx: PipelineContext) -> PipelineContext:
    from ..forecasting.arima import fit_arima_aic, live_forecast
    from ..forecasting.walkforward import month_end_live

    fast = ctx.run.fast
    out = {}
    with timer("stage forecast_live"):
        for key in ctx.run.commodities:
            prices = ctx.price_series(key)
            best, _ = fit_arima_aic(prices.values, seas_grid=None if not fast else [(0, 0, 0, 0)])
            spec = best.spec if best is not None else None
            block, _ = live_forecast(prices, spec=spec, spec_source="aic_selected_full_series")
            block["feature_coverage_end"] = ctx.notes.get("feature_coverage_end")
            if key in ctx.raw.get("daily", {}):
                gap = month_end_block(ctx.raw["daily"][key]).set_index("month")["me_gap_last"]
                block["month_end_series"] = month_end_live(prices, gap)
            out[key] = block
            log_msg(f"  {key}: {block['model']} last_obs={block['last_obs']} +1m={block['series'][0]['point']:.2f} "
                    f"+12m={block['series'][-1]['point']:.2f} converged={block['converged']}")
        ctx.live_forecasts = out
        dump_json(out, config.METRICS / "arima_live_forecasts.json")

    ctx.mark("forecast_live")
    return ctx


# ---------------------------------------------------------------------------
def stage_granger(ctx: PipelineContext) -> PipelineContext:
    from ..causality.granger import predictor_frame, run_exposure, run_two_channel, survivors

    with timer("stage granger"):
        prices = {k: ctx.price_series(k) for k in ctx.run.commodities}
        preds = predictor_frame(ctx.df_clean)
        default = run_two_channel(prices, preds, spec="default")
        exposure = run_exposure(prices, preds)
        ctx.granger = pd.concat([default, exposure], ignore_index=True)
        ctx.granger.to_csv(config.METRICS / "granger_bh_results.csv", index=False)
        surv = survivors(ctx.granger, "default")
        rev = ctx.granger[(ctx.granger.spec == "default") & (ctx.granger.direction == "y_to_x") & ctx.granger.fdr_reject]
        log_msg(f"  survivors at BH {config.GRANGER_ALPHA}: tension -> commodity {len(surv)}, commodity -> tension {len(rev)}")
        if len(exposure):
            ex = exposure[exposure.fdr_reject]
            log_msg(f"  exposure-matched country risk (own family): {int((ex.direction == 'x_to_y').sum())}/{int((exposure.direction == 'x_to_y').sum())} "
                    f"risk -> commodity, {int((ex.direction == 'y_to_x').sum())}/{int((exposure.direction == 'y_to_x').sum())} commodity -> risk")
        for _, r in surv.iterrows():
            log_msg(f"    {r['commodity']:6s} {r['label']:18s} lag={int(r['lag'])} {r['channel']} p_bh={r['p_bh']:.4f}")
        ctx.notes["granger"] = {"n_tests_default": int((ctx.granger.spec == "default").sum()),
                                "survivors_default": surv.to_dict("records"),
                                "survivors_reverse": survivors(ctx.granger, "default", "y_to_x").to_dict("records"),
                                "exposure": None if exposure.empty else {
                                    "predictors": {k: v[1] for k, v in config.GC_EXPOSURE.items()},
                                    "n_tests_x_to_y": int((exposure.direction == "x_to_y").sum()),
                                    "n_tests_y_to_x": int((exposure.direction == "y_to_x").sum()),
                                    "survivors_x_to_y": survivors(ctx.granger, "exposure", "x_to_y").to_dict("records"),
                                    "survivors_y_to_x": survivors(ctx.granger, "exposure", "y_to_x").to_dict("records")}}
    ctx.mark("granger")
    return ctx


def _gti_extend(monthly, base, countries, events, hdx, emdat, cov_end, **gti_kw):
    """Continue one GTI series past the event-level coverage with the HDX aggregates; back-test the
    estimate 12 months earlier. Display only: no model reads these files."""
    from ..gti import ESTIMATE_SOURCE, backtest_estimate, compute_gti_extended

    if hdx is None:
        return base.assign(estimated=False), None
    event_pc = acled_mod.country_month_fatalities(events, countries)
    hdx = hdx[[c for c in countries if c in hdx.columns]]
    shown, ratio = compute_gti_extended(monthly, event_pc, hdx, emdat, **gti_kw)
    cols = ["month", "gti", "conflict_sub", "climate_sub"]
    assert shown.loc[~shown["estimated"], cols].reset_index(drop=True).equals(base[cols]), "event-level GTI months moved"
    est = shown[shown["estimated"]]
    return shown, {"source": ESTIMATE_SOURCE, "file": config.ACLED_HDX_FILE.name,
                   "first": None if est.empty else est["month"].min().strftime("%Y-%m-01"),
                   "last": None if est.empty else est["month"].max().strftime("%Y-%m-01"),
                   "n_months": int(len(est)), "window_months": config.GTI_ESTIMATE_WINDOW,
                   "ratio_median": round(float(ratio.median()), 3),
                   "unmatched_countries": sorted(set(countries) - set(hdx.columns)),
                   "backtest": backtest_estimate(monthly, event_pc, hdx, emdat,
                                                 cutoff=pd.Timestamp(cov_end) - pd.DateOffset(months=12), **gti_kw)}


def stage_gti(ctx: PipelineContext) -> PipelineContext:
    """Two descriptive series: the headline global GTI (ACLED's global country set, from 2018) and the
    Africa long-run GTI (46 countries covered since 2003). Neither feeds a model."""
    from ..gti import METHOD_GLOBAL, compute_gti, raw_conflict_stable, to_live_rows, trend_diagnostics

    with timer("stage gti"):
        cov_end = pd.Timestamp(ctx.raw["acled_coverage_end"])
        emdat = ctx.raw["emdat_monthly"]
        notes = {"coverage_end": cov_end.strftime("%Y-%m-01")}
        events = acled_mod.load_acled(by_event_id=True)    # every distinct event counts
        events = events[events["event_date"] < cov_end + pd.offsets.MonthBegin(1)]
        glob_kw = dict(reference=config.GTI_GLOBAL_REFERENCE_WINDOW, start=config.GTI_GLOBAL_START,
                       method=METHOD_GLOBAL, disaster_reference=config.GTI_REFERENCE_WINDOW)
        glob_monthly = acled_mod.monthly_acled(events[events["event_date"] >= config.GTI_GLOBAL_START],
                                               countries=config.ACLED_GLOBAL_COUNTRIES)
        hdx = None
        if config.ACLED_HDX_FILE.exists():
            hdx = acled_mod.load_hdx_fatalities(countries=set(config.ACLED_GLOBAL_COUNTRIES) | set(config.ACLED_STABLE_COUNTRIES))
            ctx.vintages["acled_hdx"] = _vintage(config.ACLED_HDX_FILE, hdx.index.max())
        rule = acled_mod.stable_countries(events)
        late = acled_mod.late_starters(events)
        specs = {
            "global": (glob_monthly, config.ACLED_GLOBAL_COUNTRIES, glob_kw, config.GTI_GLOBAL_START,
                       config.GTI_GLOBAL_REFERENCE_WINDOW),
            "africa_long_run": (acled_mod.monthly_acled(events, countries=config.ACLED_STABLE_COUNTRIES),
                                config.ACLED_STABLE_COUNTRIES, {}, config.SAMPLE_START,
                                config.GTI_REFERENCE_WINDOW),
        }
        live = {}
        for name, (monthly, countries, kw, start, ref) in specs.items():
            base = compute_gti(monthly, emdat, **kw)
            ms = monthly.sort_values("month").reset_index(drop=True)
            ref_raw = raw_conflict_stable(ms)[ms["month"].between(*ref)]     # the fixed scale behind 0 and 100
            shown, estimate = _gti_extend(monthly, base, countries, events, hdx, emdat, cov_end, **kw)
            live[name] = to_live_rows(shown)
            pd.DataFrame(live[name]).to_csv(config.METRICS / f"gti_{name}.csv", index=False)
            notes[name] = {**trend_diagnostics(base), "n_countries": len(countries), "start": start.strftime("%Y-%m-01"),
                           "reference_window": [d.strftime("%Y-%m-%d") for d in ref],
                           "disaster_reference_window": [d.strftime("%Y-%m-%d") for d in config.GTI_REFERENCE_WINDOW],
                           "reference_fatalities_per_country": [round(float(ref_raw.min()), 2), round(float(ref_raw.max()), 2)],
                           "estimate": estimate}
            log_msg(f"  GTI {name}: {len(countries)} countries, corr(time)={notes[name]['corr_time_gti']:.2f}, "
                    f"latest={live[name][-1]}, back-test {estimate and estimate['backtest']}")
            if name == "global":
                ctx.gti = shown
        notes["headline"] = "global"
        notes["global"].update(
            regions={r: len(cs) for r, cs in config.ACLED_GLOBAL_REGIONS.items()},
            selection_rule=(f"events in every year {config.GTI_GLOBAL_YEARS[0]}-{config.GTI_GLOBAL_YEARS[1]} and a first event "
                            f"by {config.GTI_GLOBAL_START:%Y-%m}; seas and oceans excluded"),
            set_matches_rule=set(rule) == set(config.ACLED_GLOBAL_COUNTRIES),
            excluded_late_start=late,
            excluded_gaps=sorted(set(events.loc[events["event_date"] >= config.GTI_GLOBAL_START, "country"])
                                 - set(rule) - set(late) - {c for c in events["country"].unique() if str(c).endswith((" Ocean", " Sea"))}))
        del events
        dump_json(live, config.METRICS / "gti_live.json")
        ctx.notes["gti"] = notes
    ctx.mark("gti")
    return ctx


# ---------------------------------------------------------------------------
def _trim_windows(windows, month, coverage_end):
    """Clip test windows at the last month whose conflict features are complete."""
    from ..splits import Window, available_windows
    out = []
    for w in windows:
        te_end = min(w.test_end, pd.Timestamp(coverage_end) + pd.offsets.MonthEnd(0))
        if te_end < w.test_start:
            continue
        out.append(Window(w.idx, w.train_end, w.test_start, te_end, w.tag))
    return available_windows(out, month)


POOLED_HPO_KEY = "pooled"
POOLED_MODEL = "HistGradBoost"


def _model_cols(ctx: PipelineContext, key: str) -> list[str]:
    """The columns a commodity's classifiers may use: the frame's features minus every label
    column, narrowed to the pre-registered ``feature_whitelist`` when the spec has one."""
    from ..labels import label_columns

    spec = config.COMMODITIES[key]
    cols = [c for c in ctx.feat_cols[key] if c not in set(label_columns(spec))]
    if not spec.feature_whitelist:
        return cols
    missing = [c for c in spec.feature_whitelist if c not in cols]
    if missing:
        raise RuntimeError(f"{key}: whitelisted features not in the frame: {missing}")
    return list(spec.feature_whitelist)


def stage_hpo(ctx: PipelineContext) -> PipelineContext:
    """Tune every rolling-origin candidate on rows <= HPO_TRAIN_END so no rolling test year
    overlaps the tuning data. Cached in outputs/metrics/hpo_params.json.

    Two candidates per commodity, the boosting model of the spec and the regularised linear
    ``LogisticNet``, plus one small search for the pooled multi-commodity model. A cached entry
    is reused only when its provenance train_end matches the current constant and it holds every
    candidate, so moving HPO_TRAIN_END re-tunes everything.
    """
    from ..classify import hpo as hpo_mod
    from ..classify.models import LINEAR_CANDIDATE
    from ..classify.pooled import build_pooled_frame
    from ..classify.preprocess import fit_scaler_clip
    from ..labels import label_columns

    store = hpo_mod.load_hpo_store()
    train_end = config.HPO_TRAIN_END.strftime("%Y-%m-%d")
    force = bool(ctx.run.extra.get("force_hpo"))

    def _cached(key: str, names) -> bool:
        # valid only when tuned under the current rule and every candidate has usable parameters
        prov = store.get(key, {}).get("provenance", {})
        have = store.get(key, {}).get("models", {})
        return (not force and prov.get("train_end") == train_end and prov.get("hpo_version") == hpo_mod.HPO_VERSION
                and all(have.get(n, {}).get("params") is not None for n in names))

    def _log_results(key: str, res: dict) -> None:
        for n, r in res.items():
            if r.get("cv_pr_auc") is not None:
                log_msg(f"  {key}: {n} cv PR-AUC={r['cv_pr_auc']:.4f} params={r['params']}")

    with timer("stage hpo"):
        for key in ctx.run.commodities:
            spec = config.COMMODITIES[key]
            names = [spec.ro_model, LINEAR_CANDIDATE]
            if _cached(key, names):
                log_msg(f"  {key}: cached clean HPO ({store[key]['provenance'].get('date')}), skipping")
                continue
            frame = ctx.frames[key]
            cols = _model_cols(ctx, key)
            tr = (frame["month"] <= config.HPO_TRAIN_END).values
            y = frame.loc[tr, spec.primary_label].values.astype(int)
            report = hpo_mod.tuning_sample_report(y)
            if report["informative"]:
                sc = fit_scaler_clip(frame.loc[tr, cols].values)
                X = sc.transform(frame.loc[tr, cols].values)
                res = hpo_mod.run_hpo(X, y, model_names=names, n_trials=ctx.run.n_trials, smote_applied=False,
                                      fast=ctx.run.fast, sample_report=report, select_k=spec.ro_top_k)
                n_feat = min(len(cols), spec.ro_top_k)
            else:
                # nothing to rank trials with: the search is skipped and resolve_fallbacks fills the parameters
                log_msg(f"  {key}: tuning sample uninformative ({report['reason']}); search skipped")
                res, n_feat = hpo_mod.uninformative_results(names, report), 0
            store = hpo_mod.record(store, key, res, train_end=train_end, label=spec.primary_label, smote_applied=False,
                                   n_features=n_feat, source=f"tensionindex hpo stage, n_trials={ctx.run.n_trials}", sample=report)
            _log_results(key, res)
        pooled_names = [POOLED_MODEL, LINEAR_CANDIDATE]
        if len(ctx.run.commodities) > 1 and not _cached(POOLED_HPO_KEY, pooled_names):
            frames = {k: ctx.frames[k] for k in ctx.run.commodities}
            fcols = {k: [c for c in ctx.feat_cols[k] if c not in set(label_columns(config.COMMODITIES[k]))]
                     for k in ctx.run.commodities}
            pooled, pcols = build_pooled_frame(frames, fcols)
            tr = (pooled["month"] <= config.HPO_TRAIN_END).values
            y = pooled.loc[tr, "label"].values.astype(int)
            sc = fit_scaler_clip(pooled.loc[tr, pcols].values)
            X = sc.transform(pooled.loc[tr, pcols].values)
            report = hpo_mod.tuning_sample_report(y)
            res = hpo_mod.run_hpo(X, y, model_names=pooled_names, n_trials=ctx.run.n_trials, smote_applied=False,
                                  fast=ctx.run.fast, sample_report=report, select_k=30)
            store = hpo_mod.record(store, POOLED_HPO_KEY, res, train_end=train_end, label="primary_label_per_commodity",
                                   smote_applied=False, n_features=30,
                                   source=f"tensionindex hpo stage (pooled {'+'.join(ctx.run.commodities)}), n_trials={ctx.run.n_trials}",
                                   sample=report)
            _log_results("pooled", res)
        # a commodity whose own sample could not rank trials borrows the pooled parameters (or the preset)
        store, fallback_notes = hpo_mod.resolve_fallbacks(store, ctx.run.commodities, POOLED_HPO_KEY)
        for note in fallback_notes:
            log_msg(f"  {note}")
        hpo_mod.save_hpo_store(store)
    ctx.hpo = store
    ctx.mark("hpo")
    return ctx


def stage_classify(ctx: PipelineContext) -> PipelineContext:
    """Rolling-origin shock classifiers.

    Runs, per commodity, two candidate models (the spec's boosting model and the regularised
    linear ``LogisticNet``) over the clean windows, picks one with a pre-registered rule that
    never looks at a test label, then evaluates three label variants and a price-only /
    tension-only / all feature ablation on the same windows. A pooled model over all three
    commodities is fitted last.
    """
    from ..classify import hpo as hpo_mod
    from ..classify.ablation import ablation_rows, run_ablation, write_ablation_csv
    from ..classify.importance import permutation_importance_oow, shap_importance_oow
    from ..classify.models import LINEAR_CANDIDATE
    from ..classify.pooled import run_pooled
    from ..classify.promotion import from_rolling
    from ..classify.rolling_origin import run_rolling_origin, volatility_label_fn
    from ..classify.selection import SELECTION_RULE, select_candidate
    from ..labels import label_columns, label_description, label_series
    from ..splits import clean_windows, rolling_windows

    fast = ctx.run.fast
    store = ctx.hpo or hpo_mod.load_hpo_store()
    coverage_end = pd.Timestamp(ctx.notes.get("feature_coverage_end", "2100-01-01"))
    abl_rows = []
    with timer("stage classify"):
        for key in ctx.run.commodities:
            spec = config.COMMODITIES[key]
            frame = ctx.frames[key]
            # the frame carries every label the spec declares; none of them is a feature
            cols = _model_cols(ctx, key)
            label = label_series(frame, spec, spec.primary_label)
            if hpo_mod.params_for(store, key, spec.ro_model) is None:
                raise RuntimeError(f"{key}: no HPO params for {spec.ro_model}; run the hpo stage")
            windows = _trim_windows(clean_windows(rolling_windows(config.ROLLING_TEST_YEARS), config.HPO_TRAIN_END),
                                    frame["month"], coverage_end)

            def _imbalance(model_name: str) -> str:
                return ("scale_pos_weight (rolling-origin, no SMOTE)" if model_name == "XGBoost"
                        else "ClassWeights (rolling-origin, no SMOTE)")

            cand_runs, cand_metrics = {}, {}
            for name in (spec.ro_model, LINEAR_CANDIDATE):
                p = hpo_mod.params_for(store, key, name)
                if p is None:
                    log_msg(f"  {key}: no HPO params for candidate {name}; skipped")
                    continue
                cand_runs[name] = run_rolling_origin(frame, cols, label, windows, commodity=key,
                                                     label_name=spec.primary_label, model_name=name, params=p,
                                                     top_k=spec.ro_top_k, collect_train_oof=True)
            # pre-registered, label-free-on-test selection rule
            scores = {n: r.mean_train_oof_pr_auc for n, r in cand_runs.items()}
            best = select_candidate(scores, preferred=spec.ro_model)
            selection = {"rule": SELECTION_RULE, "n_splits": 5,
                         "evaluated_on": "training rows of each window (rf_topk screen refitted inside every fold)",
                         "applies_to": "rolling-origin candidates; no test score is used to choose any model",
                         "candidates": {n: (None if not np.isfinite(v) else float(v)) for n, v in scores.items()},
                         "selected": best}
            ro = cand_runs[best]
            chosen = from_rolling(ro, frame, cols, spec, n_boot=ctx.run.n_boot, imbalance=_imbalance(ro.model_name))
            log_msg(f"  {key} rolling-origin {ro.model_name}: {len(ro.windows)} windows, {len(ro.labels)} OOW months, "
                    f"{int(ro.labels.sum())} pos, ROC={chosen.metrics['test_roc']:.4f} PR={chosen.metrics['test_pr']:.4f} "
                    f"F1={chosen.metrics['test_f1']:.3f} thr~{chosen.metrics['threshold']:.2f} ({ro.threshold_rule})")
            for name, r in cand_runs.items():
                m = chosen.metrics if name == best else r.pooled_summary(n_boot=ctx.run.n_boot)
                cand_metrics[name] = {"model": name, "selected": name == best,
                                      "train_oof_pr_auc": selection["candidates"].get(name),
                                      **{k2: m.get(k2) for k2 in ("oow_months", "oow_positives", "base_rate", "test_roc",
                                                                  "test_pr", "test_f1", "test_brier", "test_brier_skill",
                                                                  "test_precision_at_k", "test_lift_at_k")},
                                      "ci95_roc": [m.get("test_roc_auc_lo"), m.get("test_roc_auc_hi")]}
            log_msg(f"  {key} selection ({selection['rule']}): "
                    + ", ".join(f"{n}={'nan' if v is None else format(v, '.4f')}" for n, v in selection["candidates"].items())
                    + f" -> {best}")

            variants = {}
            vol_fn = volatility_label_fn(frame["price"], q=0.75)
            var_specs = [("direction", spec.primary_label, label, None, label_description(spec, spec.primary_label,
                                                                                          ctx.label_thresholds.get(key))),
                         ("two_sided", config.TWO_SIDED_LABEL, label_series(frame, spec, config.TWO_SIDED_LABEL), None,
                          label_description(spec, config.TWO_SIDED_LABEL, ctx.label_thresholds.get(key))),
                         ("volatility_regime", "volatility_regime", label, vol_fn,
                          "|log return| above the 75% quantile of the window's TRAINING rows")]
            for vname, lname, y_v, fn, rule_txt in var_specs:
                if vname == "direction":
                    m = chosen.metrics
                else:
                    r = run_rolling_origin(frame, cols, y_v, windows, commodity=f"{key}:{vname}", label_name=lname,
                                           model_name=ro.model_name, params=hpo_mod.params_for(store, key, ro.model_name),
                                           top_k=spec.ro_top_k, label_fn=fn, collect_train_oof=True, verbose=False)
                    m = r.pooled_summary(n_boot=ctx.run.n_boot)
                variants[vname] = {"label": lname, "label_rule": rule_txt, "model": ro.model_name,
                                   "oow_months": m.get("oow_months"), "oow_positives": m.get("oow_positives"),
                                   "base_rate": m.get("base_rate"), "test_roc": m.get("test_roc"),
                                   "test_pr": m.get("test_pr"), "test_brier_skill": m.get("test_brier_skill"),
                                   "ci95_roc": [m.get("test_roc_auc_lo"), m.get("test_roc_auc_hi")]}
            log_msg(f"  {key} label variants: " + "  ".join(
                f"{n}: {v['oow_positives']}/{v['oow_months']} pos ROC={v['test_roc']:.3f} PR={v['test_pr']:.3f}"
                for n, v in variants.items()) + "  (primary stays direction)")
            ablation = run_ablation(frame, cols, label, windows, spec,
                                    hpo_mod.params_for(store, key, ro.model_name), model_name=ro.model_name,
                                    top_k=spec.ro_top_k, n_boot=min(ctx.run.n_boot, 1000),
                                    seed=config.RANDOM_STATE, verbose=True)
            abl_rows += ablation_rows(key, ablation)

            # importances on out-of-window rows only
            try:
                chosen.shap_importance = shap_importance_oow(ro, frame, cols)
                chosen.perm_importance = permutation_importance_oow(ro, frame, cols, n_repeats=5 if fast else 10)
            except Exception as e:  # noqa: BLE001
                log_msg(f"  {key}: importance failed: {e}")
            chosen.notes["feature_coverage_end"] = coverage_end.strftime("%Y-%m-01")
            chosen.notes["selection"] = selection
            chosen.notes["candidates"] = cand_metrics
            chosen.notes["variants"] = variants
            chosen.notes["ablation"] = ablation
            ctx.results[key] = chosen

        if len(ctx.run.commodities) > 1:
            try:
                src = f"hpo store [{POOLED_HPO_KEY}]"
                pooled_params = hpo_mod.params_for(store, POOLED_HPO_KEY, POOLED_MODEL)
                if pooled_params is None:
                    pooled_params, src = hpo_mod.params_for(store, "natgas", POOLED_MODEL), "hpo store [natgas]"
                if pooled_params is None:
                    raise RuntimeError(f"no {POOLED_MODEL} params for the pooled model")
                frames = {k: ctx.frames[k] for k in ctx.run.commodities}
                fcols = {k: [c for c in ctx.feat_cols[k] if c not in set(label_columns(config.COMMODITIES[k]))]
                         for k in ctx.run.commodities}
                first = ctx.frames[ctx.run.commodities[0]]
                wins = _trim_windows(clean_windows(rolling_windows(config.ROLLING_TEST_YEARS), config.HPO_TRAIN_END),
                                     first["month"], coverage_end)
                pooled = run_pooled(frames, fcols, wins, pooled_params, model_name=POOLED_MODEL,
                                    params_source=src, n_boot=ctx.run.n_boot)
                ctx.notes["pooled_classifier"] = pooled
                for k2, slice_metrics in pooled["per_commodity"].items():
                    cr = ctx.results.get(k2)
                    if cr is not None:
                        cr.notes.setdefault("candidates", {})["pooled"] = {
                            "model": f"{POOLED_MODEL} (pooled over {'+'.join(pooled['commodities'])})", "selected": False,
                            "train_oof_pr_auc": None,
                            **{c: slice_metrics.get(c) for c in ("oow_months", "oow_positives", "base_rate", "test_roc",
                                                                 "test_pr", "test_f1", "test_brier", "test_brier_skill",
                                                                 "test_precision_at_k", "test_lift_at_k")},
                            "ci95_roc": [slice_metrics.get("test_roc_auc_lo"), slice_metrics.get("test_roc_auc_hi")]}
            except Exception as e:  # noqa: BLE001
                log_msg(f"  pooled classifier failed: {type(e).__name__}: {e}")
        if abl_rows:
            log_msg(f"  ablation written to {write_ablation_csv(abl_rows).relative_to(config.REPO_ROOT)}")
    ctx.mark("classify")
    return ctx


# ---------------------------------------------------------------------------
def stage_export(ctx: PipelineContext) -> PipelineContext:
    from ..export import figures as figs
    from ..export.metrics_schema import (LONG_METRICS_FILE, build_manifest, feature_importance_frame, finalise_files,
                                         model_metrics_frame, multi_commodity_metrics_frame, write_manifest)
    from ..export.models import save_model_bundle
    from ..export.predictions import write_predictions
    from ..export.reports import print_final_summary, write_reports
    from ..classify.metrics import threshold_table

    with timer("stage export"):
        config.ensure_dirs()
        written: list[Path] = []
        # flat views
        mc = multi_commodity_metrics_frame(ctx)
        mc.to_csv(config.METRICS / "multi_commodity_metrics.csv", index=False); written.append(config.METRICS / "multi_commodity_metrics.csv")
        mm = model_metrics_frame(ctx)
        if len(mm):
            mm.to_csv(config.METRICS / "model_metrics.csv", index=False); written.append(config.METRICS / "model_metrics.csv")
        fi = feature_importance_frame(ctx)
        fi.to_csv(config.METRICS / "feature_importance.csv", index=False); written.append(config.METRICS / "feature_importance.csv")
        for key, cr in ctx.results.items():
            tt = threshold_table(cr.oow_labels, cr.oow_probs)
            tt["selected"] = np.isclose(tt["threshold"], float(cr.threshold), atol=0.006)
            tt.to_csv(config.METRICS / f"{key}_threshold_search.csv", index=False); written.append(config.METRICS / f"{key}_threshold_search.csv")
            written += save_model_bundle(cr)
        written += write_predictions(ctx)
        if ctx.forecasting is not None:
            written.append(config.METRICS / LONG_METRICS_FILE)
        for f in ("granger_bh_results.csv", "gti_live.json", "arima_live_forecasts.json", "hpo_params.json",
                  "volatility_metrics_long.csv", "ablation_metrics.csv"):
            if (config.METRICS / f).exists():
                written.append(config.METRICS / f)
        # figures
        figs.REGISTRY.manifest.clear()
        mf = figs.make_all(ctx)
        ctx.figures = mf.to_dict("records") if len(mf) else []
        log_msg(f"  {len(ctx.figures)} figures written")
        # manifest + reports
        manifest = finalise_files(build_manifest(ctx), written)
        manifest["figures"] = [f["path"] for f in ctx.figures]
        write_manifest(manifest)
        write_reports(manifest)
        ctx.notes["manifest"] = manifest
        print_final_summary(manifest)
    ctx.mark("export")
    return ctx


def stage_serve_data(ctx: PipelineContext) -> PipelineContext:
    from ..export.serving import write_serving

    with timer("stage serve_data"):
        manifest = ctx.notes.get("manifest")
        if manifest is None:
            with open(config.METRICS / "metrics_manifest.json") as f:
                manifest = json.load(f)
        preds = pd.read_csv(config.PREDICTIONS / "all_commodities_predictions.csv")
        written = write_serving(ctx, manifest, preds)
        for p in written:
            log_msg(f"  wrote {p.relative_to(config.REPO_ROOT)}")
    ctx.mark("serve_data")
    return ctx


STAGES: "OrderedDict[str, callable]" = OrderedDict([
    ("data", stage_data),
    ("features", stage_features),
    ("hpo", stage_hpo),
    ("forecast", stage_forecast),
    ("forecast_live", stage_forecast_live),
    ("volatility", stage_volatility),
    ("granger", stage_granger),
    ("gti", stage_gti),
    ("classify", stage_classify),
    ("export", stage_export),
    ("serve_data", stage_serve_data),
])
DEPENDS = {
    "data": (), "features": ("data",), "hpo": ("features",),
    "forecast": ("features",), "forecast_live": ("features",), "volatility": ("features",), "granger": ("features",),
    "gti": ("features",), "classify": ("features", "hpo"),
    "export": ("forecast", "forecast_live", "volatility", "granger", "gti", "classify"), "serve_data": ("export",),
}


def resolve(stage_names) -> list[str]:
    wanted = set()

    def add(s):
        if s in wanted:
            return
        for d in DEPENDS[s]:
            add(d)
        wanted.add(s)

    for s in (list(STAGES) if "all" in stage_names else stage_names):
        add(s)
    return [s for s in STAGES if s in wanted]


def run(stage_names, ctx: PipelineContext | None = None, *, save: bool = True, force: bool = True) -> PipelineContext:
    """Run the requested stages plus their dependencies in DAG order.

    Stages already recorded in ``ctx.notes['stages_done']`` are skipped when ``from_cache`` is set,
    except explicitly requested ones when ``force`` is True (the CLI default). The notebook calls
    with ``force=False`` so re-running a cell after a full run is instant.
    """
    ctx = ctx or PipelineContext()
    done = set(ctx.notes.get("stages_done", []))
    explicit = set(stage_names)
    for s in resolve(stage_names):
        requested = s in explicit or "all" in explicit
        if s in done and ctx.run.from_cache and not (force and requested):
            log_msg(f"stage {s}: cached")
            continue
        ctx = STAGES[s](ctx)
        if save:
            ctx.save()
    return ctx
