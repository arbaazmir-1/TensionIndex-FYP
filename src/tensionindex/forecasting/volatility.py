"""Conditional-variance (volatility) forecasting for monthly commodity log returns.

Why this module exists. The walk-forward evaluation in :mod:`tensionindex.forecasting.walkforward`
showed that no mean model beats a random walk on these three monthly price series (MASE above 1,
Diebold-Mariano p above 0.2), and that the constant-variance 90% intervals the ARIMA models imply
cover far less than 90% of outcomes (about 55% for European gas at one step). Both facts point at
the same place: whatever predictability the conflict and disaster indices carry is in the *second*
moment, not the first. This module forecasts the one-step-ahead conditional variance of the monthly
log return and asks whether the tension indices improve it.

Protocol (mirrors ``forecasting.walkforward``)
    Expanding origin, one origin per month from ``config.WALKFORWARD_ORIGIN_START``. At origin
    ``t`` every model forecasts the conditional variance of ``r_{t+1}`` (and, as a cheap extra,
    the variance of the three-month aggregate ``r_{t+1} + r_{t+2} + r_{t+3}``). Model *parameters*
    are re-estimated every ``refit_every`` origins (12 by default), exactly as the ARIMA
    walk-forward re-estimates and then appends; model *state and features* (the expanding sample
    variance, the EWMA recursion, the GARCH filter, the HAR regressor rows) update at every origin.
    Nothing dated after the origin ever enters an estimate.

Predictive distributions
    Every model is zero mean: the 90% and 50% return intervals are symmetric around zero, which is
    what the random-walk price forecast implies. The two GARCH models use the Student-t innovation
    distribution they fit (``df`` column); the others use a normal. Scores are QLIKE, MSE on the
    squared-return variance proxy, interval coverage and width, CRPS and the negative log
    predictive density, all lower-is-better except coverage.

Models
    ``constant_variance``  expanding-window sample variance about zero, ``mean(r^2)``: the
                           benchmark the constant-width ARIMA intervals use.
    ``ewma``               RiskMetrics recursion; lambda picked from {0.94, 0.8} on the training
                           Gaussian log-likelihood at every refit origin.
    ``garch11_t``          GARCH(1,1), zero mean, Student-t innovations (``arch``).
    ``gjr_garch_t``        GJR-GARCH(1,1,1), zero mean, Student-t innovations (asymmetry).
    ``har_price``          HAR regression of log realised variance on the 1, 3 and 12-month
                           averages of lagged log ``r^2``.
    ``har_tension``        ``har_price`` plus lagged tension regressors. The
                           ``har_tension`` minus ``har_price`` difference is the
                           tension-adds-value test.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import betaln
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from .. import config
from .evaluation import diebold_mariano

# Required column order of the per-commodity forecast frame (extra h=3 columns follow).
VOL_COLUMNS = ["model", "origin", "target_month", "r", "sigma2_hat", "lo90", "hi90", "lo50", "hi50", "df"]
VOL_EXTRA_COLUMNS = ["sigma2_h3", "r_h3", "target_month_h3"]

MODEL_ORDER = ("constant_variance", "ewma", "garch11_t", "gjr_garch_t", "har_price", "har_tension")
FAST_MODELS = ("constant_variance", "ewma", "garch11_t", "har_price", "har_tension")
BASELINE_MODEL = "constant_variance"

RV_FLOOR = 1e-6                     # floor on r^2 before logging (|r| >= 0.1%)
EWMA_LAMBDAS = (0.94, 0.8)          # RiskMetrics daily value and a monthly-plausible alternative
EWMA_BURN = 12                      # months used to initialise the recursion and skipped in the likelihood
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)   # six decades: the CV is not boundary-bound
HAR_LAGS = (1, 3, 12)               # monthly, quarterly, annual averages of log r^2
MIN_HAR_TRAIN = 36                  # design rows needed before a HAR fit is attempted
GARCH_SCALE = 100.0                 # arch prefers data of order 1: returns are fitted in percent
SIGMA2_CLIP = (0.05, 20.0)          # HAR guard: forecast variance kept within this factor of mean(r^2) on train
DEFAULT_BLOCK = 6                   # block length (months) of the paired block bootstrap
DEFAULT_N_BOOT = 1000


# ---------------------------------------------------------------------------
# series helpers
# ---------------------------------------------------------------------------
def log_returns(prices: pd.Series) -> pd.Series:
    """Monthly log return ``r_t = log(p_t) - log(p_{t-1})``, month-indexed, first month dropped."""
    p = pd.Series(prices).dropna().astype(float)
    r = np.log(p.clip(lower=1e-9)).diff().dropna()
    return r.rename("r")


def volatility_origins(returns: pd.Series, origin_start: pd.Timestamp = config.WALKFORWARD_ORIGIN_START,
                       *, min_history: int = 24, lead: int = 1) -> list[int]:
    """Positions of the expanding-window origins (same convention as ``walkforward._origins``).

    Origin ``i`` forecasts the return at ``i + 1``; ``lead`` reserves room for longer targets.
    """
    idx = returns.index
    first = int(np.searchsorted(idx.values, np.datetime64(pd.Timestamp(origin_start))))
    first = max(first, min_history)
    return list(range(first, len(idx) - lead))


# ---------------------------------------------------------------------------
# predictive distribution: zero mean, normal or standardised Student-t
# ---------------------------------------------------------------------------
def _is_t(df) -> bool:
    return bool(np.isfinite(df)) and float(df) > 2.0


def _t_scale(sigma: float, df: float) -> float:
    """Scale of a Student-t with ``df`` degrees of freedom whose standard deviation is ``sigma``."""
    return float(sigma) * float(np.sqrt((df - 2.0) / df))


def predictive_quantile(sigma2, df, q: float) -> float:
    """Quantile ``q`` of the zero-mean predictive distribution with variance ``sigma2``."""
    sigma = float(np.sqrt(max(float(sigma2), 1e-300)))
    if _is_t(df):
        return _t_scale(sigma, float(df)) * float(stats.t.ppf(q, float(df)))
    return sigma * float(stats.norm.ppf(q))


def predictive_interval(sigma2, df, level: float = 0.90) -> tuple[float, float]:
    """Symmetric central interval of the zero-mean predictive distribution."""
    hi = predictive_quantile(sigma2, df, 0.5 + level / 2.0)
    return -hi, hi


def neg_log_score(y, sigma2, df) -> float:
    """Negative log predictive density (lower is better)."""
    sigma = float(np.sqrt(max(float(sigma2), 1e-300)))
    if _is_t(df):
        s = _t_scale(sigma, float(df))
        return float(-stats.t.logpdf(float(y) / s, float(df)) + np.log(s))
    return float(-stats.norm.logpdf(float(y), scale=sigma))


def crps_normal(y, sigma) -> float:
    """CRPS of a zero-mean normal with standard deviation ``sigma`` (Gneiting and Raftery, 2007)."""
    sigma = float(sigma)
    if sigma <= 0:
        return float(abs(y))
    w = float(y) / sigma
    return float(sigma * (w * (2.0 * stats.norm.cdf(w) - 1.0) + 2.0 * stats.norm.pdf(w) - 1.0 / np.sqrt(np.pi)))


def crps_student_t(y, sigma, df) -> float:
    """CRPS of a zero-mean Student-t with standard deviation ``sigma`` and ``df`` degrees of freedom.

    Closed form for the standard t from Jordan, Krueger and Lerch (2019), scoringRules:
    ``CRPS(y) = y (2 F(y) - 1) + 2 f(y) (nu + y^2)/(nu - 1)
                - (2 sqrt(nu)/(nu - 1)) B(1/2, nu - 1/2) / B(1/2, nu/2)^2``
    evaluated at ``y / s`` and multiplied by the scale ``s`` (the distribution is location 0).
    """
    df = float(df)
    if not _is_t(df):
        return crps_normal(y, sigma)
    s = _t_scale(float(sigma), df)
    if s <= 0:
        return float(abs(y))
    z = float(y) / s
    term1 = z * (2.0 * stats.t.cdf(z, df) - 1.0)
    term2 = 2.0 * stats.t.pdf(z, df) * (df + z * z) / (df - 1.0)
    term3 = (2.0 * np.sqrt(df) / (df - 1.0)) * float(np.exp(betaln(0.5, df - 0.5) - 2.0 * betaln(0.5, df / 2.0)))
    return float(s * (term1 + term2 - term3))


def crps(y, sigma2, df=np.nan) -> float:
    """CRPS of the zero-mean predictive distribution implied by ``sigma2`` and ``df``."""
    sigma = float(np.sqrt(max(float(sigma2), 1e-300)))
    return crps_student_t(y, sigma, df) if _is_t(df) else crps_normal(y, sigma)


# ---------------------------------------------------------------------------
# loss functions
# ---------------------------------------------------------------------------
def qlike_loss(y, sigma2) -> np.ndarray:
    """QLIKE: ``log sigma2 + y^2 / sigma2`` (robust to a noisy variance proxy, Patton 2011)."""
    y, s2 = np.asarray(y, float), np.clip(np.asarray(sigma2, float), 1e-300, None)
    return np.log(s2) + y ** 2 / s2


def var_squared_error(y, sigma2) -> np.ndarray:
    """Squared error of the variance forecast against the ``r^2`` proxy."""
    y, s2 = np.asarray(y, float), np.asarray(sigma2, float)
    return (y ** 2 - s2) ** 2


def crps_series(y, sigma2, df) -> np.ndarray:
    y, s2, d = np.asarray(y, float), np.asarray(sigma2, float), np.asarray(df, float)
    return np.array([crps(yi, si, di) for yi, si, di in zip(y, s2, d)])


def log_score_series(y, sigma2, df) -> np.ndarray:
    y, s2, d = np.asarray(y, float), np.asarray(sigma2, float), np.asarray(df, float)
    return np.array([neg_log_score(yi, si, di) for yi, si, di in zip(y, s2, d)])


def dm_on_losses(loss1, loss2, h: int = 1) -> tuple[float, float]:
    """Diebold-Mariano on two paired loss series, reusing ``evaluation.diebold_mariano``.

    That helper builds its loss differential as ``|e1|^p - |e2|^p``. QLIKE and the log score can be
    negative, so both series are shifted by one common constant that makes them non-negative and
    ``power=1`` is used: ``|l1 + c| - |l2 + c| = l1 - l2`` exactly, so the test is unchanged.
    A negative statistic means the FIRST series has the lower loss.
    """
    l1, l2 = np.asarray(loss1, float), np.asarray(loss2, float)
    ok = np.isfinite(l1) & np.isfinite(l2)
    if ok.sum() < 8:
        return float("nan"), float("nan")
    l1, l2 = l1[ok], l2[ok]
    shift = max(0.0, -float(min(l1.min(), l2.min()))) + 1.0
    return diebold_mariano(l1 + shift, l2 + shift, h=int(h), power=1)


def block_bootstrap_ci(diffs, *, block: int = DEFAULT_BLOCK, n_boot: int = DEFAULT_N_BOOT,
                       level: float = 0.95, seed: int = config.RANDOM_STATE) -> tuple[float, float]:
    """Percentile CI for the mean of a paired loss difference, moving-block bootstrap."""
    d = np.asarray(diffs, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < block + 1:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    offs = np.arange(block)
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = (starts[b][:, None] + offs[None, :]).ravel()[:n]
        means[b] = d[idx].mean()
    lo = float(np.percentile(means, (1 - level) / 2 * 100))
    hi = float(np.percentile(means, (1 + level) / 2 * 100))
    return lo, hi


# ---------------------------------------------------------------------------
# model runs
# ---------------------------------------------------------------------------
@dataclass
class ModelRun:
    """One model's walk-forward output: one row per origin."""
    sigma2: np.ndarray
    sigma2_h3: np.ndarray
    df: np.ndarray
    meta: dict = field(default_factory=dict)


def _expanding_var(r: np.ndarray, upto: int) -> float:
    """Sample variance about zero of ``r[:upto + 1]`` (the zero-mean predictive distribution's scale)."""
    x = r[: upto + 1]
    return float(np.mean(x ** 2)) if len(x) else float("nan")


def run_constant_variance(r: np.ndarray, origins: list[int], refit_every: int = 12) -> ModelRun:
    """Expanding-window sample variance of returns: the benchmark the ARIMA intervals imply."""
    s2 = np.array([_expanding_var(r, i) for i in origins], float)
    return ModelRun(s2, 3.0 * s2, np.full(len(origins), np.nan),
                    {"rule": "expanding mean of r^2 up to the origin", "refits": len(origins)})


def _ewma_path(r2: np.ndarray, lam: float, burn: int = EWMA_BURN) -> tuple[np.ndarray, float]:
    """One-step-ahead EWMA variances for every in-sample month plus the next-month forecast."""
    n = len(r2)
    out = np.empty(n)
    s = float(np.mean(r2[: min(burn, n)])) if n else float("nan")
    for t in range(n):
        out[t] = s
        s = lam * s + (1.0 - lam) * r2[t]
    return out, float(s)


def _ewma_loglik(r2: np.ndarray, lam: float, burn: int = EWMA_BURN) -> float:
    path, _ = _ewma_path(r2, lam, burn)
    p, y2 = path[burn:], r2[burn:]
    if not len(p):
        return -np.inf
    p = np.clip(p, 1e-300, None)
    return float(np.sum(-0.5 * (np.log(2 * np.pi * p) + y2 / p)))


def run_ewma(r: np.ndarray, origins: list[int], refit_every: int = 12,
             lambdas: tuple[float, ...] = EWMA_LAMBDAS) -> ModelRun:
    """RiskMetrics EWMA. Selection rule: at every refit origin the candidate lambdas are run over
    the training returns (after a 12-month burn-in) and the one with the higher Gaussian
    log-likelihood is kept until the next refit. The recursion itself updates every origin."""
    r2 = r ** 2
    s2 = np.empty(len(origins))
    lam, since, chosen = None, 0, []
    for k, i in enumerate(origins):
        train2 = r2[: i + 1]
        if lam is None or since >= refit_every:
            lam = max(lambdas, key=lambda L: _ewma_loglik(train2, L))
            chosen.append((int(i), float(lam)))
            since = 0
        since += 1
        _, s2[k] = _ewma_path(train2, lam)
    return ModelRun(s2, 3.0 * s2, np.full(len(origins), np.nan),
                    {"rule": "lambda picked on the training Gaussian log-likelihood at every refit",
                     "candidates": list(lambdas), "selected": chosen, "refits": len(chosen)})


def run_garch(r: np.ndarray, origins: list[int], refit_every: int = 12, *, asymmetric: bool = False,
              dist: str = "t") -> ModelRun:
    """GARCH(1,1) or GJR-GARCH(1,1,1), zero mean, Student-t innovations, via ``arch``.

    Parameters are estimated at every ``refit_every``-th origin; in between the same parameters
    filter the new observation (``arch_model(...).fix(params)``), which is the variance-model
    analogue of the ARIMA walk-forward's ``append(refit=False)``. Forecasts are the analytic
    ``forecast(horizon=3)`` variances; ``sigma2_h3`` sums them.
    """
    from arch import arch_model

    y_all = np.asarray(r, float) * GARCH_SCALE
    o = 1 if asymmetric else 0
    n = len(origins)
    s2, s2_3, dfs = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    params, since, meta = None, 0, {"refits": 0, "failures": 0, "fallbacks": 0, "dist": dist,
                                    "asymmetric": bool(asymmetric), "last_params": None}
    for k, i in enumerate(origins):
        y = y_all[: i + 1]
        if params is None or since >= refit_every:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = arch_model(y, mean="Zero", vol="GARCH", p=1, o=o, q=1, dist=dist).fit(
                        disp="off", show_warning=False)
                params = res.params.copy()
                meta["refits"] += 1
                since = 0
            except Exception:  # noqa: BLE001  (keep the walk-forward going on a failed fit)
                meta["failures"] += 1
        since += 1
        if params is None:
            s2[k] = _expanding_var(r, i)
            s2_3[k] = 3.0 * s2[k]
            meta["fallbacks"] += 1
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fixed = arch_model(y, mean="Zero", vol="GARCH", p=1, o=o, q=1, dist=dist).fix(params.values)
                fc = fixed.forecast(horizon=3, reindex=False)
            v = np.asarray(fc.variance.values, float).ravel()[:3]
            if not np.all(np.isfinite(v)) or np.any(v <= 0):
                raise ValueError("non-positive variance forecast")
            s2[k] = float(v[0]) / GARCH_SCALE ** 2
            s2_3[k] = float(v.sum()) / GARCH_SCALE ** 2
            dfs[k] = float(params.get("nu", np.nan)) if dist == "t" else np.nan
        except Exception:  # noqa: BLE001
            s2[k] = _expanding_var(r, i)
            s2_3[k] = 3.0 * s2[k]
            meta["fallbacks"] += 1
    meta["last_params"] = None if params is None else {k: float(v) for k, v in params.items()}
    return ModelRun(s2, s2_3, dfs, meta)


# ---------------------------------------------------------------------------
# HAR models
# ---------------------------------------------------------------------------
def har_log_rv(r: np.ndarray, floor: float = RV_FLOOR) -> np.ndarray:
    """Log realised-variance proxy ``log(max(r^2, floor))``."""
    return np.log(np.clip(np.asarray(r, float) ** 2, floor, None))


def har_features(x: np.ndarray, t: int, lags: tuple[int, ...] = HAR_LAGS) -> np.ndarray | None:
    """HAR row for target month ``t``: averages of ``x`` over the 1, 3 and 12 months ending at ``t-1``."""
    if t < max(lags):
        return None
    return np.array([float(np.mean(x[t - L: t])) for L in lags])


def _har_design(x: np.ndarray, rows: range | list[int], exog: np.ndarray | None,
                lags: tuple[int, ...] = HAR_LAGS) -> np.ndarray:
    out = []
    for t in rows:
        f = har_features(x, t, lags)
        if exog is not None:
            f = np.concatenate([f, exog[t]])
        out.append(f)
    return np.asarray(out, float)


@dataclass
class HarFit:
    model: Ridge
    scaler: StandardScaler
    smear: float
    alpha: float
    lo: float
    hi: float
    col_means: np.ndarray


def _fit_har(x: np.ndarray, upto: int, exog: np.ndarray | None, *, alphas=RIDGE_ALPHAS,
             lags: tuple[int, ...] = HAR_LAGS, var_train: float = 1.0) -> HarFit | None:
    """Fit the HAR (ridge) regression on training rows only: targets ``x[t]`` for ``t <= upto``.

    Ridge alpha rule: chosen from ``alphas`` by 3-fold ``TimeSeriesSplit`` on the training rows,
    minimising mean squared error on ``log`` realised variance. Missing exogenous values are
    filled with training-row means and every column is standardised on training rows.
    The log-normal retransformation uses Duan's smearing factor estimated on the training rows.
    """
    rows = list(range(max(lags), upto + 1))
    if len(rows) < MIN_HAR_TRAIN:
        return None
    X = _har_design(x, rows, exog, lags)
    y = x[rows]
    col_means = np.nanmean(X, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    X = np.where(np.isfinite(X), X, col_means)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    best_alpha, best_mse = float(alphas[0]), np.inf
    if len(rows) >= 40 and len(alphas) > 1:
        splitter = TimeSeriesSplit(n_splits=3)
        for a in alphas:
            errs = []
            for tr, te in splitter.split(Xs):
                m = Ridge(alpha=float(a)).fit(Xs[tr], y[tr])
                errs.append(float(np.mean((y[te] - m.predict(Xs[te])) ** 2)))
            mse = float(np.mean(errs))
            if mse < best_mse:
                best_alpha, best_mse = float(a), mse
    model = Ridge(alpha=best_alpha).fit(Xs, y)
    fitted = model.predict(Xs)
    smear = float(np.mean(np.exp(y) / np.clip(np.exp(fitted), 1e-300, None)))
    if not np.isfinite(smear) or smear <= 0:
        smear = 1.0
    return HarFit(model, scaler, smear, best_alpha, SIGMA2_CLIP[0] * var_train, SIGMA2_CLIP[1] * var_train, col_means)


def _har_predict(fit: HarFit, x: np.ndarray, t: int, exog: np.ndarray | None,
                 lags: tuple[int, ...] = HAR_LAGS) -> float:
    f = har_features(x, t, lags)
    if f is None:
        return float("nan")
    if exog is not None:
        f = np.concatenate([f, exog[t]])
    f = np.where(np.isfinite(f), f, fit.col_means)
    xhat = float(fit.model.predict(fit.scaler.transform(f.reshape(1, -1)))[0])
    return float(np.clip(np.exp(xhat) * fit.smear, fit.lo, fit.hi))


def run_har(r: np.ndarray, origins: list[int], refit_every: int = 12, *, exog: np.ndarray | None = None,
            alphas=RIDGE_ALPHAS, lags: tuple[int, ...] = HAR_LAGS) -> ModelRun:
    """HAR-style forecast of the realised-variance proxy, with or without tension regressors.

    ``exog`` is aligned row-for-row with ``r``: row ``t`` holds regressors that are already lagged,
    so they are known at origin ``t-1`` and may be used to forecast month ``t`` (the convention
    ``walkforward.walk_forward_arima`` uses for its horizon-1 exogenous rows).
    Coefficients, the ridge alpha, the scaler and the smearing factor are re-estimated every
    ``refit_every`` origins on rows up to the origin; the regressor rows update every origin.
    The three-month aggregate iterates the regression forward, feeding back the predicted log
    variance and holding the exogenous row at its last known value.
    """
    x = har_log_rv(r)
    n = len(origins)
    s2, s2_3 = np.full(n, np.nan), np.full(n, np.nan)
    fit, since, meta = None, 0, {"refits": 0, "alphas": [], "n_exog": 0 if exog is None else int(exog.shape[1]),
                                 "rule": "ridge alpha by 3-fold TimeSeriesSplit on training rows"}
    for k, i in enumerate(origins):
        if fit is None or since >= refit_every:
            new = _fit_har(x, i, exog, alphas=alphas, lags=lags, var_train=_expanding_var(r, i))
            if new is not None:
                fit, since = new, 0
                meta["refits"] += 1
                meta["alphas"].append((int(i), float(new.alpha)))
        since += 1
        if fit is None:
            s2[k] = _expanding_var(r, i)
            s2_3[k] = 3.0 * s2[k]
            continue
        s2[k] = _har_predict(fit, x, i + 1, exog, lags)
        # three-month aggregate: iterate with the predicted log variance fed back and the
        # exogenous row held at its last known value
        ex_iter = None
        if exog is not None:
            last = exog[min(i + 1, len(exog) - 1)].reshape(1, -1)
            ex_iter = np.vstack([exog[: i + 2], np.repeat(last, 3, axis=0)])
        total, xi = s2[k], list(x[: i + 1]) + [float(np.log(max(s2[k], RV_FLOOR)))]
        for _ in (2, 3):
            xa = np.asarray(xi, float)
            t_next = len(xa)
            v = _har_predict(fit, xa, t_next, ex_iter, lags)
            total += v
            xi.append(float(np.log(max(v, RV_FLOOR))))
        s2_3[k] = float(total)
    return ModelRun(s2, s2_3, np.full(n, np.nan), meta)


# ---------------------------------------------------------------------------
# walk-forward driver
# ---------------------------------------------------------------------------
def build_forecast_frame(returns: pd.Series, origins: list[int], runs: dict[str, ModelRun]) -> pd.DataFrame:
    """Long frame of one-step forecasts with predictive intervals (plus the h=3 aggregate)."""
    idx, vals = returns.index, returns.values.astype(float)
    rows = []
    for name, run in runs.items():
        for k, i in enumerate(origins):
            s2, df = float(run.sigma2[k]), float(run.df[k])
            lo90, hi90 = predictive_interval(s2, df, 0.90)
            lo50, hi50 = predictive_interval(s2, df, 0.50)
            j3 = i + 3
            rows.append({
                "model": name, "origin": idx[i], "target_month": idx[i + 1], "r": float(vals[i + 1]),
                "sigma2_hat": s2, "lo90": lo90, "hi90": hi90, "lo50": lo50, "hi50": hi50, "df": df,
                "sigma2_h3": float(run.sigma2_h3[k]),
                "r_h3": float(vals[i + 1: j3 + 1].sum()) if j3 < len(vals) else np.nan,
                "target_month_h3": idx[j3] if j3 < len(vals) else pd.NaT,
            })
    return pd.DataFrame(rows, columns=VOL_COLUMNS + VOL_EXTRA_COLUMNS)


def run_volatility(returns: pd.Series, *, exog: pd.DataFrame | None = None, models=MODEL_ORDER,
                   origin_start: pd.Timestamp = config.WALKFORWARD_ORIGIN_START, refit_every: int = 12,
                   min_history: int = 24) -> tuple[pd.DataFrame, dict]:
    """Run every requested variance model over the expanding-origin walk-forward.

    ``exog`` is month-indexed and already lagged (see :func:`tension_exog_frame`); it is reindexed
    onto the return index, so row ``t`` carries information known at origin ``t-1``.
    """
    r = returns.values.astype(float)
    origins = volatility_origins(returns, origin_start, min_history=min_history)
    if len(origins) < 8:
        raise ValueError(f"only {len(origins)} volatility origins from {origin_start:%Y-%m}: need at least 8")
    X = None
    if exog is not None and len(exog.columns):
        X = exog.reindex(returns.index).astype(float).values
    runs: dict[str, ModelRun] = {}
    for name in models:
        if name == "constant_variance":
            runs[name] = run_constant_variance(r, origins, refit_every)
        elif name == "ewma":
            runs[name] = run_ewma(r, origins, refit_every)
        elif name == "garch11_t":
            runs[name] = run_garch(r, origins, refit_every, asymmetric=False)
        elif name == "gjr_garch_t":
            runs[name] = run_garch(r, origins, refit_every, asymmetric=True)
        elif name == "har_price":
            runs[name] = run_har(r, origins, refit_every, exog=None)
        elif name == "har_tension":
            if X is None:
                continue
            runs[name] = run_har(r, origins, refit_every, exog=X)
        else:
            raise ValueError(f"unknown volatility model {name!r}")
    frame = build_forecast_frame(returns, origins, runs)
    meta = {
        "models": {k: v.meta for k, v in runs.items()},
        "n_origins": len(origins),
        "refit_every": int(refit_every),
        "origin_start": pd.Timestamp(origin_start).strftime("%Y-%m-%d"),
        "exog_columns": [] if exog is None else list(exog.columns),
    }
    return frame, meta


def tension_exog_frame(df_clean: pd.DataFrame, extra: pd.DataFrame | None = None,
                       extra_cols: tuple[str, ...] = ()) -> pd.DataFrame:
    """Month-indexed, already-lagged tension regressors for ``har_tension``.

    ``disaster_severity_score`` is shifted by one month here (as ``arimax.exog_frame_for`` does);
    the ``*_lag1`` columns and ``hh_vol_3m`` are lagged in the feature layer already, so the row
    dated ``t`` only contains information published before ``t`` began.
    """
    base = df_clean.copy()
    out = pd.DataFrame(index=pd.DatetimeIndex(base["month"]))
    if "disaster_severity_score" in base.columns:
        out["disaster_severity_lag1"] = base["disaster_severity_score"].shift(1).values
    for c in ("gpr_lag1", "gepu_lag1", "gprt_lag1"):
        if c in base.columns:
            out[c] = base[c].values
    if extra is not None and len(extra_cols):
        ex = extra.set_index(pd.DatetimeIndex(extra["month"]))
        for c in extra_cols:
            if c in ex.columns:
                out[c] = ex[c].reindex(out.index).values
    return out


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
_HORIZON_COLS = {1: ("r", "sigma2_hat", "target_month"), 3: ("r_h3", "sigma2_h3", "target_month_h3")}


def _losses(g: pd.DataFrame, horizon: int) -> dict[str, np.ndarray]:
    rcol, scol, _ = _HORIZON_COLS[horizon]
    ok = g[rcol].notna() & g[scol].notna()
    y, s2, df = g.loc[ok, rcol].values, g.loc[ok, scol].values, g.loc[ok, "df"].values
    return {"origin": g.loc[ok, "origin"].values, "y": y, "sigma2": s2, "df": df,
            "qlike": qlike_loss(y, s2), "mse_var": var_squared_error(y, s2),
            "crps": crps_series(y, s2, df), "log_score": log_score_series(y, s2, df)}


def score_volatility(frame: pd.DataFrame, *, horizons: tuple[int, ...] = (1, 3),
                     baseline: str = BASELINE_MODEL, n_boot: int = DEFAULT_N_BOOT,
                     block: int = DEFAULT_BLOCK, seed: int = config.RANDOM_STATE) -> tuple[pd.DataFrame, dict]:
    """Long metric rows and the manifest summary for one commodity's forecast frame.

    Coverage is computed from the stored 90% and 50% intervals at ``h=1``; at ``h=3`` the interval
    is rebuilt from the aggregate variance. Diebold-Mariano p-values compare each model's QLIKE and
    CRPS loss series with the baseline's over the common origins, HAC-corrected at the horizon.
    """
    rows: list[dict] = []
    summary: dict = {"models": {}}
    by_model = {m: g.sort_values("origin").reset_index(drop=True) for m, g in frame.groupby("model")}
    for h in horizons:
        loss_by_model = {m: _losses(g, h) for m, g in by_model.items()}
        base = loss_by_model.get(baseline)
        for m, L in loss_by_model.items():
            g = by_model[m]
            rcol, scol, tcol = _HORIZON_COLS[h]
            ok = g[rcol].notna() & g[scol].notna()
            n = int(ok.sum())
            if not n:
                continue
            tstart = pd.Timestamp(g.loc[ok, tcol].min()).strftime("%Y-%m-%d")
            tend = pd.Timestamp(g.loc[ok, tcol].max()).strftime("%Y-%m-%d")
            if h == 1:
                lo90, hi90 = g.loc[ok, "lo90"].values, g.loc[ok, "hi90"].values
                lo50, hi50 = g.loc[ok, "lo50"].values, g.loc[ok, "hi50"].values
            else:
                iv90 = np.array([predictive_interval(s2, d, 0.90) for s2, d in zip(L["sigma2"], L["df"])])
                iv50 = np.array([predictive_interval(s2, d, 0.50) for s2, d in zip(L["sigma2"], L["df"])])
                lo90, hi90, lo50, hi50 = iv90[:, 0], iv90[:, 1], iv50[:, 0], iv50[:, 1]
            y = L["y"]
            vals = {
                "qlike": float(np.mean(L["qlike"])), "mse_var": float(np.mean(L["mse_var"])),
                "crps": float(np.mean(L["crps"])), "log_score": float(np.mean(L["log_score"])),
                "cov90": float(np.mean((y >= lo90) & (y <= hi90))),
                "cov50": float(np.mean((y >= lo50) & (y <= hi50))),
                "mean_width90": float(np.mean(hi90 - lo90)), "mean_width50": float(np.mean(hi50 - lo50)),
                "mean_sigma2": float(np.mean(L["sigma2"])),
            }
            if base is not None and m != baseline:
                common = np.intersect1d(L["origin"], base["origin"])
                if len(common) >= 8:
                    i_m = np.isin(L["origin"], common)
                    i_b = np.isin(base["origin"], common)
                    for metric in ("qlike", "crps"):
                        stat, p = dm_on_losses(L[metric][i_m], base[metric][i_b], h=h)
                        vals[f"dm_stat_{metric}_vs_constant"] = stat
                        vals[f"dm_p_{metric}_vs_constant"] = p
            for metric, value in vals.items():
                rows.append({"model": m, "horizon": int(h), "metric": metric, "value": float(value),
                             "n_forecasts": n, "test_start": tstart, "test_end": tend})
            if h == 1:
                summary["models"][m] = {k: vals.get(k, float("nan")) for k in (
                    "qlike", "mse_var", "cov90", "cov50", "mean_width90", "crps", "log_score",
                    "dm_p_qlike_vs_constant", "dm_p_crps_vs_constant")}
                summary.setdefault("n_forecasts", n)
                summary.setdefault("test_start", tstart)
                summary.setdefault("test_end", tend)

    if summary["models"]:
        summary["best_by_qlike"] = min(summary["models"], key=lambda m: summary["models"][m]["qlike"])
        summary["best_by_crps"] = min(summary["models"], key=lambda m: summary["models"][m]["crps"])
    # tension adds value: har_tension minus har_price at h = 1
    if {"har_tension", "har_price"} <= set(by_model):
        lt, lp = _losses(by_model["har_tension"], 1), _losses(by_model["har_price"], 1)
        common = np.intersect1d(lt["origin"], lp["origin"])
        it, ip = np.isin(lt["origin"], common), np.isin(lp["origin"], common)
        tav = {}
        for metric in ("qlike", "crps"):
            d = lt[metric][it] - lp[metric][ip]
            _, p = dm_on_losses(lt[metric][it], lp[metric][ip], h=1)
            tav[f"{metric}_delta"] = float(np.mean(d))
            tav[f"{metric}_dm_p"] = float(p)
            if metric == "qlike":
                lo, hi = block_bootstrap_ci(d, block=block, n_boot=n_boot, seed=seed)
                tav["qlike_delta_ci95"] = [lo, hi]
        tav["n_forecasts"] = int(len(common))
        tav["rule"] = "negative delta means the tension regressors lower the loss"
        summary["tension_adds_value"] = tav
        for metric in ("qlike", "crps"):
            rows.append({"model": "har_tension_vs_har_price", "horizon": 1, "metric": f"{metric}_delta",
                         "value": tav[f"{metric}_delta"], "n_forecasts": tav["n_forecasts"],
                         "test_start": summary.get("test_start"), "test_end": summary.get("test_end")})
            rows.append({"model": "har_tension_vs_har_price", "horizon": 1, "metric": f"{metric}_dm_p",
                         "value": tav[f"{metric}_dm_p"], "n_forecasts": tav["n_forecasts"],
                         "test_start": summary.get("test_start"), "test_end": summary.get("test_end")})
        for side, v in zip(("lo", "hi"), tav["qlike_delta_ci95"]):
            rows.append({"model": "har_tension_vs_har_price", "horizon": 1, "metric": f"qlike_delta_ci95_{side}",
                         "value": float(v), "n_forecasts": tav["n_forecasts"],
                         "test_start": summary.get("test_start"), "test_end": summary.get("test_end")})
    return pd.DataFrame(rows), summary
