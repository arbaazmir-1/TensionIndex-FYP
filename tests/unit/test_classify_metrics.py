"""Probabilistic scoring metrics, on cases small enough to check by hand."""
import numpy as np
import pytest
from scipy.optimize import minimize

from tensionindex.classify.metrics import (alert_budget_k, brier_skill_score, calibration_slope_intercept,
                                           classification_summary, expected_calibration_error, lift_at_k, log_loss,
                                           paired_block_bootstrap, precision_at_k, safe_pr_auc, safe_roc_auc)


def test_brier_skill_against_evaluation_base_rate():
    y = [0, 0, 1, 1]
    p = [0.1, 0.2, 0.3, 0.4]
    # Brier = mean(.01, .04, .49, .36) = 0.225; reference p=0.5 gives 0.25
    assert brier_skill_score(y, p) == pytest.approx(1 - 0.225 / 0.25)
    # a perfect forecast scores 1, the reference itself scores 0
    assert brier_skill_score([0, 1], [0.0, 1.0]) == pytest.approx(1.0)
    assert brier_skill_score([0, 1], [0.5, 0.5]) == pytest.approx(0.0)


def test_brier_skill_accepts_a_per_row_reference():
    y = np.array([0, 1])
    p = np.array([0.5, 0.5])
    ref = np.array([0.25, 0.25])          # reference Brier = mean(.0625, .5625) = 0.3125
    assert brier_skill_score(y, p, ref) == pytest.approx(1 - 0.25 / 0.3125)
    # a worse-than-climatology forecast is negative
    assert brier_skill_score([0, 0, 0, 1], [0.9, 0.9, 0.9, 0.1], 0.25) < 0


def test_log_loss_hand_computed():
    assert log_loss([1, 0], [0.5, 0.5]) == pytest.approx(np.log(2))
    assert log_loss([1], [0.8]) == pytest.approx(-np.log(0.8))
    assert log_loss([0, 1], [0.25, 0.75]) == pytest.approx(-np.log(0.75))
    assert log_loss([1], [0.0]) < 40 and np.isfinite(log_loss([1], [0.0]))   # clipped, not infinite


def test_calibration_slope_matches_an_independent_mle():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1.5, 200)                       # logit of the score
    p = 1 / (1 + np.exp(-z))
    y = (rng.random(200) < 1 / (1 + np.exp(-(0.4 + 0.6 * z)))).astype(int)
    slope, intercept = calibration_slope_intercept(y, p)

    def nll(b):
        eta = b[0] + b[1] * z
        return float(np.sum(np.logaddexp(0, eta) - y * eta))

    ref = minimize(nll, np.array([0.0, 1.0]), method="BFGS").x
    assert intercept == pytest.approx(ref[0], abs=1e-3)
    assert slope == pytest.approx(ref[1], abs=1e-3)


def test_calibration_of_a_perfectly_calibrated_score_is_one_and_zero():
    n = 4000
    rng = np.random.default_rng(7)
    p = np.linspace(0.02, 0.98, n)
    y = (rng.random(n) < p).astype(int)               # outcomes drawn from the scores themselves
    slope, intercept = calibration_slope_intercept(y, p)
    assert slope == pytest.approx(1.0, abs=0.12)
    assert intercept == pytest.approx(0.0, abs=0.12)
    assert all(np.isnan(v) for v in calibration_slope_intercept([0, 0, 0], [0.1, 0.2, 0.3]))   # one class


def test_expected_calibration_error_quantile_bins():
    # two equal-count bins: |0 - 0.15| and |1 - 0.35|, weighted 0.5 each
    assert expected_calibration_error([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4], n_bins=2) == pytest.approx(0.4)
    # a calibrated set has (almost) no gap
    p = np.repeat([0.0, 1.0], 50)
    y = np.repeat([0, 1], 50)
    assert expected_calibration_error(y, p, n_bins=10) == pytest.approx(0.0)
    # one bin per row reduces to the mean absolute error
    assert expected_calibration_error([0, 1], [0.25, 0.75], n_bins=2) == pytest.approx(0.25)


def test_alert_budget_and_precision_at_k():
    assert alert_budget_k(100, 0.12) == 12
    assert alert_budget_k(10, 0.001) == 1            # never an empty budget
    assert alert_budget_k(10, 5.0) == 10
    y = [0, 0, 1, 1, 0, 1, 0, 0, 0, 0]               # 3 of 10 positive
    p = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
    # base rate 0.3 -> k = 3; the top 3 scores hold one positive
    assert precision_at_k(y, p) == pytest.approx(1 / 3)
    assert precision_at_k(y, p, k=4) == pytest.approx(0.5)
    assert lift_at_k(y, p) == pytest.approx((1 / 3) / 0.3)
    # a perfect ranking fills the budget with positives
    assert precision_at_k([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert lift_at_k([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(2.0)


def test_precision_at_k_uses_the_supplied_training_base_rate():
    y = [1] + [0] * 19
    p = list(np.linspace(1.0, 0.0, 20))
    assert precision_at_k(y, p, base_rate=0.05) == pytest.approx(1.0)      # k = 1
    assert precision_at_k(y, p, base_rate=0.50) == pytest.approx(0.1)      # k = 10


def test_paired_block_bootstrap_is_paired_reproducible_and_signed():
    rng = np.random.default_rng(3)
    y = (rng.random(96) < 0.2).astype(int)
    good = np.clip(0.2 + 0.5 * y + 0.1 * rng.normal(size=96), 0, 1)
    bad = rng.random(96)
    a = paired_block_bootstrap(y, good, bad, safe_roc_auc, block=6, n_boot=200)
    b = paired_block_bootstrap(y, good, bad, safe_roc_auc, block=6, n_boot=200)
    assert a == b                                                        # seeded, so reproducible
    assert a["value"] == pytest.approx(safe_roc_auc(y, good) - safe_roc_auc(y, bad))
    assert a["ci95"][0] < a["value"] < a["ci95"][1]
    assert a["ci95"][0] > 0 and a["share_positive"] > 0.9                # the good score really is better
    same = paired_block_bootstrap(y, good, good, safe_pr_auc, n_boot=100)
    assert same["value"] == 0.0 and same["ci95"] == [0.0, 0.0]           # identical scores cancel exactly
    with pytest.raises(ValueError):
        paired_block_bootstrap(y, good, bad[:10], safe_roc_auc, n_boot=10)


def test_classification_summary_carries_every_new_key():
    rng = np.random.default_rng(11)
    y = (rng.random(80) < 0.25).astype(int)
    p = np.clip(0.25 + 0.4 * y + 0.15 * rng.normal(size=80), 0.01, 0.99)
    s = classification_summary(y, p, 0.5)
    for k in ("test_brier_skill", "test_log_loss", "test_cal_slope", "test_cal_intercept", "test_ece",
              "test_precision_at_k", "test_lift_at_k"):
        assert k in s and np.isfinite(s[k]), k
    assert s["brier_skill_reference"] == "evaluation_base_rate"
    assert s["test_roc"] > 0.5 and s["test_brier_skill"] > 0
    s_train = classification_summary(y, p, 0.5, base_rate_ref=np.full(len(y), 0.1))
    assert s_train["brier_skill_reference"] == "training_base_rate"
    assert s_train["k_alert_budget"] == alert_budget_k(len(y), 0.1)
    assert s_train["test_brier_skill"] != s["test_brier_skill"]
