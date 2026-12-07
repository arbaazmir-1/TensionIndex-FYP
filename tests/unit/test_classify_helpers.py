import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from tensionindex import config
from tensionindex.classify.metrics import bootstrap_test_ci, classification_summary, safe_pr_auc, safe_roc_auc
from tensionindex.classify.oof import pooled_oof_probs
from tensionindex.classify.preprocess import fit_scaler_clip
from tensionindex.classify.thresholds import is_degenerate, threshold_base_rate_matched
from tensionindex.splits import clean_windows, rolling_windows


def test_safe_metrics_single_class():
    assert safe_roc_auc([0, 0, 0], [0.1, 0.2, 0.3]) == 0.5
    assert safe_pr_auc([0, 0, 0], [0.1, 0.2, 0.3]) == 0.0


def test_base_rate_matched_threshold_tracks_base_rate():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.12).astype(int)
    p = rng.random(500)
    t = threshold_base_rate_matched(y, p)
    assert abs((p >= t).mean() - y.mean()) < 0.03


def test_degeneracy():
    y = np.array([0] * 30 + [1] * 6)
    p = np.concatenate([np.linspace(0.05, 0.6, 30), np.linspace(0.3, 0.9, 6)])
    assert is_degenerate(y, p, thr=0.01)          # flags everything
    assert not is_degenerate(y, p, thr=0.65)      # precision well above base rate


def test_oof_folds_are_chronological(monkeypatch):
    seen = []

    class Spy(LogisticRegression):
        def fit(self, X, y, **kw):
            seen.append(X[:, 0].max())
            return super().fit(X, y, **kw)

    n = 120
    X = np.column_stack([np.arange(n, dtype=float), np.random.default_rng(2).normal(size=n)])
    y = (np.random.default_rng(3).random(n) < 0.3).astype(int)
    py, pp = pooled_oof_probs(Spy(max_iter=200), X, y, n_splits=5)
    assert len(py) == len(pp) > 0
    assert seen == sorted(seen)   # each fold trains on a prefix that grows


def test_scaler_clip_bounds():
    X = np.random.default_rng(4).normal(size=(200, 3))
    X[0, 0] = 50.0
    sc = fit_scaler_clip(X)
    Z = sc.transform(X)
    assert Z[:, 0].max() <= sc.hi[0] + 1e-12


def test_block_bootstrap_reproducible_and_contains_point():
    rng = np.random.default_rng(5)
    y = (rng.random(72) < 0.15).astype(int)
    p = np.clip(0.2 + 0.4 * y + 0.2 * rng.normal(size=72), 0, 1)
    a = bootstrap_test_ci(y, p, 0.4, n_boot=200, block=6)
    b = bootstrap_test_ci(y, p, 0.4, n_boot=200, block=6)
    assert a == b
    s = classification_summary(y, p, 0.4)
    assert a["roc_auc"][0] <= s["test_roc"] <= a["roc_auc"][1]


def test_windows_and_cleaning():
    w = rolling_windows(range(2019, 2025))
    assert len(w) == 6 and all(a.test_end < b.test_start for a, b in zip(w, w[1:]))
    assert all(x.train_end < x.test_start for x in w)
    assert [x.idx for x in clean_windows(w, pd.Timestamp("2021-12-31"))] == [4, 5, 6]
    assert [x.idx for x in clean_windows(w, config.HPO_TRAIN_END)] == [1, 2, 3, 4, 5, 6]
