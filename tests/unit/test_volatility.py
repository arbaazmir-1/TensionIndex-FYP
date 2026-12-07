"""Unit tests for the volatility workstream: synthetic data only, a few seconds in total."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tensionindex.forecasting.volatility import (VOL_COLUMNS, _is_t, _t_scale, block_bootstrap_ci, crps, crps_normal,
                                                 crps_student_t, dm_on_losses, har_log_rv,
                                                 log_returns, predictive_interval, qlike_loss, run_har,
                                                 run_volatility, score_volatility, tension_exog_frame,
                                                 volatility_origins)


def crps_numeric(y, sigma2, df=np.nan, *, spread: float = 40.0, points: int = 40001) -> float:
    """CRPS by numerical integration of ``(F(x) - 1{x >= y})^2`` (reference for the closed forms)."""
    sigma = float(np.sqrt(max(float(sigma2), 1e-300)))
    if _is_t(df):
        s, dist = _t_scale(sigma, float(df)), stats.t(float(df))
        cdf = lambda x: dist.cdf(x / s)  # noqa: E731
    else:
        cdf = lambda x: stats.norm.cdf(x / sigma)  # noqa: E731
    half = spread * sigma + abs(float(y))
    grid = np.linspace(-half, half, points)
    integrand = (cdf(grid) - (grid >= float(y)).astype(float)) ** 2
    return float(np.trapezoid(integrand, grid))


def _months(n: int) -> pd.DatetimeIndex:
    return pd.date_range("1993-01-01", periods=n, freq="MS")


def _garch_returns(seed: int = 2, n: int = 400, omega: float = 1e-4, alpha: float = 0.15,
                   beta: float = 0.80, nu: int = 7) -> pd.Series:
    """GARCH(1,1) with standardised Student-t innovations."""
    rng = np.random.default_rng(seed)
    s2, r = np.empty(n), np.empty(n)
    s2[0] = omega / (1 - alpha - beta)
    for t in range(n):
        if t:
            s2[t] = omega + alpha * r[t - 1] ** 2 + beta * s2[t - 1]
        r[t] = np.sqrt(s2[t]) * rng.standard_t(nu) / np.sqrt(nu / (nu - 2))
    return pd.Series(r, index=_months(n), name="r")


@pytest.fixture(scope="module")
def garch_returns():
    return _garch_returns()


@pytest.fixture(scope="module")
def iid_returns():
    rng = np.random.default_rng(102)
    return pd.Series(rng.normal(0, 0.08, 400), index=_months(400), name="r")


# ---------------------------------------------------------------------------
def test_log_returns_and_origins():
    prices = pd.Series([100.0, 110.0, 99.0], index=_months(3))
    r = log_returns(prices)
    assert len(r) == 2 and r.index[0] == prices.index[1]
    assert r.iloc[0] == pytest.approx(np.log(1.1))
    idx = _months(200)
    origins = volatility_origins(pd.Series(np.zeros(200), index=idx), idx[100])
    assert origins[0] == 100 and origins[-1] == 198          # origin i forecasts i + 1


def test_garch_beats_constant_variance_on_a_garch_series(garch_returns):
    frame, meta = run_volatility(garch_returns, models=("constant_variance", "garch11_t"),
                                 origin_start=garch_returns.index[250])
    _, summary = score_volatility(frame, horizons=(1,), n_boot=50)
    g, c = summary["models"]["garch11_t"], summary["models"]["constant_variance"]
    assert g["qlike"] < c["qlike"]
    assert summary["best_by_qlike"] == "garch11_t"
    assert 0.85 <= g["cov90"] <= 0.95
    assert np.isfinite(g["dm_p_qlike_vs_constant"])
    assert (frame.loc[frame.model == "garch11_t", "df"] > 2).all()    # Student-t innovations


def test_constant_variance_is_calibrated_on_iid_normal(iid_returns):
    frame, _ = run_volatility(iid_returns, models=("constant_variance", "garch11_t"),
                              origin_start=iid_returns.index[250])
    _, summary = score_volatility(frame, horizons=(1,), n_boot=50)
    g, c = summary["models"]["garch11_t"], summary["models"]["constant_variance"]
    assert 0.85 <= c["cov90"] <= 0.95
    assert g["qlike"] > c["qlike"] - 0.05        # GARCH cannot meaningfully beat a constant variance


def test_forecast_frame_schema_and_intervals(garch_returns):
    frame, _ = run_volatility(garch_returns, models=("constant_variance",),
                              origin_start=garch_returns.index[300])
    assert list(frame.columns)[:len(VOL_COLUMNS)] == VOL_COLUMNS
    assert (frame["target_month"] > frame["origin"]).all()
    assert (frame["hi90"] > frame["hi50"]).all() and (frame["lo90"] < frame["lo50"]).all()
    sigma = np.sqrt(frame["sigma2_hat"].values)
    assert np.allclose(frame["hi90"].values, sigma * stats.norm.ppf(0.95))


def test_predictive_interval_student_t_matches_its_variance():
    lo, hi = predictive_interval(0.04, 6.0, 0.90)
    scale = 0.2 * np.sqrt((6 - 2) / 6)
    assert hi == pytest.approx(scale * stats.t.ppf(0.95, 6))
    assert lo == pytest.approx(-hi)
    assert stats.t(6, scale=scale).var() == pytest.approx(0.04)


@pytest.mark.parametrize("y,sigma2,df", [(0.05, 0.01, np.nan), (-0.2, 0.04, np.nan), (0.0, 0.01, np.nan),
                                         (0.0, 0.01, 5.0), (0.3, 0.02, 8.0), (-0.1, 0.005, 3.5),
                                         (0.12, 0.0025, 20.0)])
def test_crps_closed_form_matches_numerical_integral(y, sigma2, df):
    assert crps(y, sigma2, df) == pytest.approx(crps_numeric(y, sigma2, df), rel=2e-3, abs=1e-6)


def test_crps_normal_at_the_mean_is_the_known_constant():
    # CRPS(N(0, s^2), 0) = s (2 phi(0) - 1/sqrt(pi)) = s / sqrt(pi) * (sqrt(2) - 1)
    s = 0.3
    assert crps_normal(0.0, s) == pytest.approx(s * (np.sqrt(2) - 1) / np.sqrt(np.pi))
    assert crps_student_t(0.0, s, 500.0) == pytest.approx(crps_normal(0.0, s), rel=5e-3)


def test_har_uses_training_rows_only():
    """Perturbing a return after the origin must not move that origin's forecast."""
    r = _garch_returns(seed=5, n=320)
    exog = pd.DataFrame({"x": np.arange(len(r), dtype=float) / 10.0}, index=r.index)
    origins = volatility_origins(r, r.index[200])
    X = exog.values
    base_price = run_har(r.values, origins, 12, exog=None)
    base_tens = run_har(r.values, origins, 12, exog=X)

    k = 30                                   # the origin whose forecast must not change
    j = origins[k] + 5                       # a return five months after that origin's target
    r2 = r.copy()
    r2.iloc[j] = r2.iloc[j] * 12.0 + 0.5
    pert_price = run_har(r2.values, origins, 12, exog=None)
    pert_tens = run_har(r2.values, origins, 12, exog=X)
    assert pert_price.sigma2[k] == pytest.approx(base_price.sigma2[k], rel=1e-12)
    assert pert_tens.sigma2[k] == pytest.approx(base_tens.sigma2[k], rel=1e-12)
    # and the perturbation does reach later origins, so the test is not vacuous
    later = next(i for i, o in enumerate(origins) if o > j)
    assert pert_price.sigma2[later] != pytest.approx(base_price.sigma2[later], rel=1e-9)


def test_har_log_rv_is_floored():
    x = har_log_rv(np.array([0.0, 0.1, -0.2]))
    assert np.isfinite(x).all() and x[0] == pytest.approx(np.log(1e-6))


def test_diebold_mariano_helper_handles_negative_losses():
    rng = np.random.default_rng(7)
    l1 = rng.normal(-5.0, 1.0, 80)
    l2 = l1 + rng.normal(0.4, 0.5, 80)       # second series is clearly worse
    stat, p = dm_on_losses(l1, l2, h=1)
    assert np.isfinite(stat) and np.isfinite(p)
    assert 0.0 <= p <= 1.0 and stat < 0      # negative statistic: the first series has the lower loss
    # the shift used inside must not change the answer
    stat2, p2 = dm_on_losses(l1 + 100.0, l2 + 100.0, h=1)
    assert stat2 == pytest.approx(stat) and p2 == pytest.approx(p)
    assert np.isnan(dm_on_losses(l1[:4], l2[:4])[1])


def test_qlike_is_minimised_at_the_true_variance():
    y = np.array([0.1, -0.1, 0.2, -0.2])
    truth = float(np.mean(y ** 2))
    losses = [qlike_loss(y, np.full(4, s)).mean() for s in (truth * 0.5, truth, truth * 2)]
    assert losses[1] < losses[0] and losses[1] < losses[2]


def test_block_bootstrap_ci_brackets_the_mean():
    rng = np.random.default_rng(11)
    d = rng.normal(0.3, 1.0, 120)
    lo, hi = block_bootstrap_ci(d, block=6, n_boot=400)
    assert lo < d.mean() < hi
    assert np.isnan(block_bootstrap_ci(d[:3], block=6, n_boot=50)[0])


def test_tension_exog_frame_is_lagged():
    months = _months(10)
    df_clean = pd.DataFrame({"month": months, "disaster_severity_score": np.arange(10.0),
                             "gpr_lag1": np.arange(10.0) * 2, "gepu_lag1": np.arange(10.0) * 3,
                             "gprt_lag1": np.arange(10.0) * 4, "other": 1.0})
    extra = pd.DataFrame({"month": months, "storage_lag1": np.arange(10.0), "hh_vol_3m": np.arange(10.0)})
    f = tension_exog_frame(df_clean, extra=extra, extra_cols=("storage_lag1", "hh_vol_3m"))
    assert list(f.columns) == ["disaster_severity_lag1", "gpr_lag1", "gepu_lag1", "gprt_lag1",
                               "storage_lag1", "hh_vol_3m"]
    assert np.isnan(f["disaster_severity_lag1"].iloc[0])
    assert f["disaster_severity_lag1"].iloc[3] == 2.0          # shifted by one month
    assert "other" not in f.columns


def test_scores_and_tension_summary_are_complete():
    r = _garch_returns(seed=9, n=300)
    rng = np.random.default_rng(4)
    exog = pd.DataFrame({"tension": rng.normal(0, 1, len(r))}, index=r.index)
    frame, meta = run_volatility(r, exog=exog, models=("constant_variance", "ewma", "har_price", "har_tension"),
                                 origin_start=r.index[200])
    rows, summary = score_volatility(frame, n_boot=100)
    assert set(rows.columns) == {"model", "horizon", "metric", "value", "n_forecasts", "test_start", "test_end"}
    assert set(rows.horizon) == {1, 3}
    for m in ("constant_variance", "ewma", "har_price", "har_tension"):
        got = summary["models"][m]
        assert all(np.isfinite(got[k]) for k in ("qlike", "mse_var", "cov90", "cov50", "mean_width90",
                                                 "crps", "log_score"))
    tav = summary["tension_adds_value"]
    lo, hi = tav["qlike_delta_ci95"]
    assert lo <= tav["qlike_delta"] <= hi
    assert np.isfinite(tav["qlike_dm_p"]) and np.isfinite(tav["crps_dm_p"])
    # pure noise must not look like a large improvement
    assert tav["qlike_delta"] > -0.5
    assert meta["models"]["ewma"]["selected"][0][1] in (0.94, 0.8)
