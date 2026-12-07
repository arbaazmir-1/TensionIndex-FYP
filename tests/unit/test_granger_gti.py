import numpy as np
import pandas as pd

from tensionindex import config
from tensionindex.causality.granger import bh_correct, granger_pair, run_granger_channel
from tensionindex.causality.stationarity import adf_pvalue, make_stationary
from tensionindex.data.acled import monthly_acled
from tensionindex.data.emdat import monthly_emdat
from tensionindex.gti import compute_gti, conflict_subscore


def _months(n=260):
    return pd.date_range("2003-01-01", periods=n, freq="MS")


def test_true_lagged_cause_detected_in_right_direction_only():
    rng = np.random.default_rng(3)
    n = 260
    x = pd.Series(rng.normal(size=n), index=_months(n))
    y = 0.8 * x.shift(1) + pd.Series(rng.normal(size=n), index=x.index)
    fwd = granger_pair(y, x, 2)
    rev = granger_pair(x, y, 2)
    assert fwd[0]["p_value"] < 0.001
    assert rev[0]["p_value"] > 0.05


def test_trending_level_spuriously_causes_trending_volatility_in_levels_only():
    """The real-data failure mode: a trending predictor vs a volatility proxy whose
    level drifts up. In levels the F-test is tiny; after differencing/demeaning it is not."""
    rng = np.random.default_rng(5)
    n = 260
    t = np.arange(n)
    x = pd.Series(0.05 * t + np.cumsum(rng.normal(size=n)), index=_months(n))          # I(1) + drift
    y = pd.Series(np.abs(rng.normal(size=n)) * (1 + 0.03 * t), index=x.index)          # |shock| with rising scale
    p_level = granger_pair(y, x, 2)[0]["p_value"]
    p_stat = granger_pair(make_stationary(y, "demean_rolling24"), make_stationary(x, "diff"), 2)[0]["p_value"]
    assert adf_pvalue(x) > 0.05
    assert p_level < 0.05      # the spurious result
    assert p_stat > 0.05 and p_stat > p_level   # gone once both sides are stationary


def test_nan_rows_dropped_not_zero_filled():
    rng = np.random.default_rng(7)
    n = 200
    x = pd.Series(rng.normal(size=n), index=_months(n))
    x.iloc[:40] = np.nan
    y = pd.Series(rng.normal(size=n), index=x.index)
    r = granger_pair(y, x, 1)
    assert r[0]["n_obs"] == n - 40 - 1


def test_bh_is_per_family_and_monotone():
    df = pd.DataFrame({"commodity": ["a"] * 3 + ["b"] * 3, "channel": "c", "direction": "x_to_y", "spec": "s",
                       "p_value": [0.001, 0.02, 0.5, 0.9, 0.95, 0.99]})
    out = bh_correct(df, alpha=0.10)
    assert out.loc[0, "fdr_reject"] and not out.loc[3, "fdr_reject"]
    assert (out.groupby("commodity")["p_bh"].apply(lambda s: s.is_monotonic_increasing)).all()


def test_channel_runner_emits_both_directions_and_transforms():
    rng = np.random.default_rng(9)
    n = 240
    idx = _months(n)
    price = pd.Series(50 * np.exp(np.cumsum(rng.normal(0, .05, n))), index=idx)
    preds = pd.DataFrame({"disaster_severity_score": rng.exponential(5, n), "gpr_lag1": 100 + np.cumsum(rng.normal(size=n)),
                          "gepu_lag1": 150 + np.cumsum(rng.normal(size=n))}, index=idx)
    out = run_granger_channel({"brent": price}, preds, y_kind="abs_return", max_lag=2, channel="vol")
    assert set(out.direction) == {"x_to_y", "y_to_x"}
    assert set(out.x_transform) == {"diff", "dlog"}


def test_gti_is_coverage_invariant(acled_events, emdat_rows):
    stable = [f"S{i}" for i in range(6)]
    m_stable = monthly_acled(acled_events, countries=stable)
    # add a synthetic country that mirrors S0 exactly from 2015 onward: coverage doubles, intensity per country unchanged
    dup = acled_events[(acled_events.country == "S0") & (acled_events.event_date >= "2015-01-01")].copy()
    dup["country"] = "S_dup"
    m_more = monthly_acled(pd.concat([acled_events, dup]), countries=stable + ["S_dup"])
    ref = (pd.Timestamp("2003-01-01"), pd.Timestamp("2012-12-31"))
    a = conflict_subscore(m_stable, reference=ref).set_index("month")["conflict_sub"]
    b = conflict_subscore(m_more, reference=ref).set_index("month")["conflict_sub"]
    post = a.index >= "2015-01-01"
    # per-country normalisation keeps the score close; the duplicate is one of 7 countries with S0's profile
    assert np.abs(a[post] - b[post]).mean() < 0.15 * a[post].abs().mean() + 1e-9
    # a min-max over all countries would jump with coverage
    em = monthly_emdat(emdat_rows)
    g = compute_gti(m_stable, em, reference=ref)
    assert g["gti"].notna().all() and (g["gti"] >= 0).all()


def test_gti_fixed_reference_history_stable(acled_events, emdat_rows):
    stable = [f"S{i}" for i in range(6)]
    em = monthly_emdat(emdat_rows)
    ref = (pd.Timestamp("2003-01-01"), pd.Timestamp("2015-12-31"))
    full = compute_gti(monthly_acled(acled_events, countries=stable), em, reference=ref)
    trunc_events = acled_events[acled_events.event_date < "2022-01-01"]
    part = compute_gti(monthly_acled(trunc_events, countries=stable), em, reference=ref)
    j = full.merge(part, on="month", suffixes=("_full", "_part"))
    assert np.allclose(j["gti_full"], j["gti_part"])


def test_hdx_ratio_rule_and_estimated_flag(acled_events, emdat_rows):
    from tensionindex.data.acled import country_month_fatalities
    from tensionindex.gti import ESTIMATE_SOURCE, compute_gti_extended, hdx_ratios, to_live_rows

    stable = [f"S{i}" for i in range(6)]
    ev = acled_events.assign(event_date=pd.to_datetime(acled_events.event_date))
    end = pd.Timestamp("2019-12-01")
    m = monthly_acled(ev[ev.event_date <= "2019-12-31"], countries=stable)
    pc = country_month_fatalities(ev[ev.event_date <= "2019-12-31"], stable)
    # HDX runs 2x the event-level count for S0..S4 and to 2020-06; S5 has no HDX deaths in the window
    hdx = (country_month_fatalities(ev, stable) * 2.0).reindex(pd.date_range("2003-01-01", "2020-06-01", freq="MS"), fill_value=0)
    hdx.loc["2019-01-01":"2019-12-01", "S5"] = 0
    hdx.loc["2020-01-01":, "S5"] = 10
    em = monthly_emdat(emdat_rows)
    ref = (pd.Timestamp("2003-01-01"), pd.Timestamp("2015-12-31"))

    ratio = hdx_ratios(pc, hdx, end, window=12)
    win = pd.date_range(end=end, periods=12, freq="MS")
    pooled = pc.loc[win].sum().sum() / hdx.loc[win].sum().sum()
    assert np.allclose(ratio[stable[:5]], 0.5) and np.isclose(ratio["S5"], pooled)

    g, _ = compute_gti_extended(m, pc, hdx, em, window=12, reference=ref)
    base = compute_gti(m, em, reference=ref)
    cols = ["month", "gti", "conflict_sub", "climate_sub"]
    assert g.loc[~g.estimated, cols].reset_index(drop=True).equals(base[cols])          # history untouched
    assert list(g.loc[g.estimated, "month"]) == list(pd.date_range("2020-01-01", "2020-06-01", freq="MS"))
    # the estimated months equal the GTI of the scaled HDX totals fed through the same computation
    future = hdx.loc["2020-01-01":]
    est = pd.DataFrame({"month": future.index, "total_fatalities": (future * ratio).sum(axis=1).to_numpy(),
                        "n_countries_covered": int(round(m.n_countries_covered.tail(12).mean()))})
    want = compute_gti(pd.concat([m, est], ignore_index=True), em, reference=ref)
    assert np.allclose(g["gti"], want["gti"])
    rows = to_live_rows(g)
    assert all(r.get("estimated") is True and r["source"] == ESTIMATE_SOURCE for r in rows if r["date"] >= "2020-01-01")
    assert not any("estimated" in r for r in rows if r["date"] < "2020-01-01")


def test_hdx_aggregates_never_reach_features_or_models():
    """Only stage gti (and refresh-data) may touch the HDX file; feature frames, classifiers,
    forecasts and Granger tests are built without it."""
    import inspect
    import pathlib

    import tensionindex
    from tensionindex.pipeline import stages

    for name, fn in stages.STAGES.items():
        if name != "gti":
            assert "hdx" not in inspect.getsource(fn).lower(), name
    root = pathlib.Path(tensionindex.__file__).parent
    users = {p.relative_to(root).as_posix() for p in root.rglob("*.py")
             if "load_hdx_fatalities" in p.read_text() or "ACLED_HDX_FILE" in p.read_text()}
    assert users <= {"config.py", "data/acled.py", "data/refresh.py", "pipeline/stages.py"}, users
    assert config.ACLED_HDX_FILE not in config.ACLED_FILES


def _events(spec):
    """{country: (first_month, last_month, skip_years)} -> one 1-fatality event per month."""
    rows = [{"event_date": m, "country": c, "fatalities": 1, "event_type": "Battles"}
            for c, (a, b, skip) in spec.items() for m in pd.date_range(a, b, freq="MS") if m.year not in skip]
    return pd.DataFrame(rows)


def test_global_stable_set_rule():
    from tensionindex.data.acled import late_starters, stable_countries

    ev = _events({"A": ("2016-01-01", "2024-12-01", ()), "B": ("2018-01-01", "2024-12-01", ()),
                  "Late": ("2018-03-01", "2024-12-01", ()), "US": ("2020-01-01", "2024-12-01", ()),
                  "Gap": ("2017-01-01", "2024-12-01", (2021,)), "Indian Ocean": ("2017-01-01", "2024-12-01", ())})
    assert stable_countries(ev, years=(2018, 2024), start=pd.Timestamp("2018-01-01")) == ["A", "B"]
    assert late_starters(ev, start=pd.Timestamp("2018-01-01")) == {"Late": "2018-03", "US": "2020-01"}
    # the configured set is grouped by region, unique, and keeps late starters out
    assert len(set(config.ACLED_GLOBAL_COUNTRIES)) == len(config.ACLED_GLOBAL_COUNTRIES)
    assert "United States" not in config.ACLED_GLOBAL_COUNTRIES and "Ukraine" in config.ACLED_GLOBAL_COUNTRIES
    assert set(config.ACLED_STABLE_COUNTRIES) <= set(config.ACLED_GLOBAL_COUNTRIES)


def _global_kw():
    from tensionindex.gti import METHOD_GLOBAL
    return dict(reference=config.GTI_GLOBAL_REFERENCE_WINDOW, start=config.GTI_GLOBAL_START, method=METHOD_GLOBAL,
                disaster_reference=config.GTI_REFERENCE_WINDOW)


def test_global_gti_fixed_reference(acled_events, emdat_rows):
    from tensionindex.gti import disaster_subscore

    ev = acled_events.assign(event_date=pd.to_datetime(acled_events.event_date))
    ev = ev[ev.event_date >= config.GTI_GLOBAL_START]
    countries = sorted(ev.country.unique())
    em = monthly_emdat(emdat_rows)
    full = compute_gti(monthly_acled(ev, countries=countries), em, **_global_kw())
    part = compute_gti(monthly_acled(ev[ev.event_date < "2021-01-01"], countries=countries), em, **_global_kw())
    assert full["month"].min() == config.GTI_GLOBAL_START
    j = full.merge(part, on="month", suffixes=("_full", "_part"))
    assert len(j) == 36 and np.allclose(j["gti_full"], j["gti_part"])            # new months never rescale history
    ref = full[full["month"] <= config.GTI_GLOBAL_REFERENCE_WINDOW[1]]
    assert ref["conflict_sub"].max() <= 100 + 1e-6 and ref["conflict_sub"].min() >= 0   # 0-100 on the reference window
    # disaster sub-score keeps the 2003-2019 EM-DAT reference
    d = disaster_subscore(em, reference=config.GTI_REFERENCE_WINDOW).set_index("month")["climate_sub"]
    assert np.allclose(full.set_index("month")["climate_sub"], d.reindex(full["month"]).fillna(0))


def test_global_gti_estimated_flag(acled_events, emdat_rows):
    from tensionindex.data.acled import country_month_fatalities
    from tensionindex.gti import METHOD_GLOBAL, compute_gti_extended, to_live_rows

    ev = acled_events.assign(event_date=pd.to_datetime(acled_events.event_date))
    ev = ev[ev.event_date >= config.GTI_GLOBAL_START]
    countries = sorted(ev.country.unique())
    seen = ev[ev.event_date <= "2023-06-30"]
    m = monthly_acled(seen, countries=countries)
    pc = country_month_fatalities(seen, countries)
    hdx = country_month_fatalities(ev, countries).astype(float)
    em = monthly_emdat(emdat_rows)
    g, _ = compute_gti_extended(m, pc, hdx, em, window=12, **_global_kw())
    base = compute_gti(m, em, **_global_kw())
    cols = ["month", "gti", "conflict_sub", "climate_sub"]
    assert g.loc[~g.estimated, cols].reset_index(drop=True).equals(base[cols])
    assert g.loc[g.estimated, "month"].min() == pd.Timestamp("2023-07-01") and g["method"].eq(METHOD_GLOBAL).all()
    rows = to_live_rows(g)
    assert rows[0]["date"] == "2018-01-01"
    assert all(r.get("estimated") is True for r in rows if r["date"] >= "2023-07-01")


def test_gti_changes_nothing_in_model_features():
    """The GTI is descriptive: no stage before export and no feature, model, forecast or Granger
    module reads the GTI, its country sets or its output files."""
    import inspect
    import pathlib
    import re

    import tensionindex
    from tensionindex.pipeline import stages

    pat = re.compile(r"ACLED_GLOBAL|GTI_GLOBAL|ACLED_STABLE|\bctx\.gti\b|gti_live|gti_global|gti_africa|from \.+gti import")
    for name, fn in stages.STAGES.items():
        if name not in ("gti", "export", "serve_data"):
            assert not pat.search(inspect.getsource(fn)), name
    root = pathlib.Path(tensionindex.__file__).parent
    users = {p.relative_to(root).as_posix() for p in root.rglob("*.py") if pat.search(p.read_text())}
    assert users <= {"config.py", "gti.py", "data/acled.py", "pipeline/stages.py", "export/figures.py",
                     "export/serving.py", "export/reports.py", "compare.py", "checks.py"}, users
