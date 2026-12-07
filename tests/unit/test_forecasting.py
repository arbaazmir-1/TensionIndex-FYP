import numpy as np
import pandas as pd
import pytest

from tensionindex.forecasting.arima import ORDER_GRID, RANDOM_WALK, fit_arima_aic, fit_sarimax, forecast_levels, live_forecast
from tensionindex.forecasting.baselines import drift, insample_naive_mae, naive, seasonal_naive
from tensionindex.forecasting.evaluation import coverage, diebold_mariano, mape, mase, score_forecasts
from tensionindex.forecasting.walkforward import walk_forward_arima, walk_forward_baselines


def test_baseline_formulas():
    train = np.array([10.0, 12.0, 11.0, 13.0])
    assert np.allclose(naive(train, 3), [13, 13, 13])
    assert np.allclose(drift(train, 2), [14, 15])          # slope (13-10)/3 = 1
    s = np.arange(1, 25, dtype=float)
    assert np.allclose(seasonal_naive(s, 14), list(s[-12:]) + list(s[-12:-10]))
    assert insample_naive_mae(train) == pytest.approx(np.mean([2, 1, 2]))


def test_grid_contains_random_walk():
    assert (0, 1, 0) in ORDER_GRID


def test_random_walk_walkforward_has_unit_mase_and_calibrated_intervals(rw_prices):
    wf = walk_forward_baselines(rw_prices, horizons=(1, 3), origin_start=pd.Timestamp("2015-01-01"))
    scale = insample_naive_mae(rw_prices[rw_prices.index <= "2015-01-01"].values)
    sc = score_forecasts(wf, scale)
    m1 = sc[(sc.model == "naive") & (sc.horizon == 1) & (sc.metric == "mase")]["value"].iloc[0]
    assert 0.8 < m1 < 1.25
    wf_rw, meta = walk_forward_arima(rw_prices, spec=RANDOM_WALK, model_name="random_walk", horizons=(1,),
                                     origin_start=pd.Timestamp("2015-01-01"), refit_every=24)
    cov = coverage(wf_rw["actual"], wf_rw["lo"], wf_rw["hi"])
    assert 0.82 <= cov <= 0.97
    # random-walk point forecast in log space equals the last observation
    naive_pts = wf[(wf.model == "naive") & (wf.horizon == 1)].set_index("origin")["point"]
    rw_pts = wf_rw.set_index("origin")["point"]
    common = naive_pts.index.intersection(rw_pts.index)
    assert np.allclose(naive_pts.loc[common], rw_pts.loc[common], rtol=1e-6)


def test_ar_series_arima_beats_naive(ar_prices):
    wf_b = walk_forward_baselines(ar_prices, horizons=(1,), origin_start=pd.Timestamp("2016-01-01"))
    wf_a, meta = walk_forward_arima(ar_prices, spec=((1, 1, 0), (0, 0, 0, 0)), model_name="arima", horizons=(1,),
                                    origin_start=pd.Timestamp("2016-01-01"), refit_every=24)
    scale = insample_naive_mae(ar_prices[ar_prices.index <= "2016-01-01"].values)
    sc = score_forecasts(pd.concat([wf_b, wf_a]), scale)
    m_ar = sc[(sc.model == "arima") & (sc.metric == "mase")]["value"].iloc[0]
    m_nv = sc[(sc.model == "naive") & (sc.metric == "mase")]["value"].iloc[0]
    assert m_ar < m_nv
    dm_p = sc[(sc.model == "arima") & (sc.metric == "dm_p_vs_naive")]["value"].iloc[0]
    assert dm_p < 0.05


def test_diebold_mariano_identical_errors_is_uninformative():
    e = np.random.default_rng(1).normal(size=60)
    stat, p = diebold_mariano(e, e)
    assert np.isnan(stat) or abs(stat) < 1e-8 or p > 0.99


def test_mean_point_exceeds_median(rw_prices):
    y = np.log(rw_prices.values[:150])
    fr = fit_sarimax(y, (0, 1, 1))
    med = forecast_levels(fr.res, 12, point="median")["point"]
    mean = forecast_levels(fr.res, 12, point="mean")["point"]
    assert (mean.values > med.values).all()


def test_aic_selection_excludes_nonconverged(monkeypatch, rw_prices):
    import tensionindex.forecasting.arima as A
    real = A.fit_sarimax

    def fake(y, order, seasonal=(0, 0, 0, 0), **kw):
        fr = real(y, order, seasonal, **kw)
        if order == (0, 1, 0):
            fr.converged = False
            fr.aic = -1e9  # would win on AIC alone
        return fr

    monkeypatch.setattr(A, "fit_sarimax", fake)
    best, table = A.fit_arima_aic(rw_prices.values[:120], seas_grid=[(0, 0, 0, 0)])
    assert best.order != (0, 1, 0)
    assert (~table["converged"]).sum() >= 1


def test_live_forecast_schema(rw_prices):
    block, res = live_forecast(rw_prices, spec=((0, 1, 1), (0, 0, 0, 0)), horizon=12)
    assert len(block["series"]) == 12
    assert block["series"][0]["date"] == "2025-01-01"
    assert block["point_type"] == "median" and block["log_space"] is True
    assert all(s["ci_lower"] >= 0 for s in block["series"])
    widths = [s["ci_upper"] - s["ci_lower"] for s in block["series"]]
    assert widths[-1] > widths[0]
