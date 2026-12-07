"""Labels (including the two-sided twin) and the rolling windows that start in 2015."""
import numpy as np
import pandas as pd
import pytest

from tensionindex import config
from tensionindex.classify.rolling_origin import volatility_label_fn
from tensionindex.labels import label_columns, label_description, make_targets
from tensionindex.pipeline.stages import _trim_windows
from tensionindex.splits import available_windows, clean_windows, rolling_windows


@pytest.fixture
def returns():
    months = pd.date_range("2003-01-01", periods=240, freq="MS")
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.0, 0.09, len(months)))
    r.iloc[:6] = [0.20, -0.20, 0.05, -0.05, 0.11, -0.11]     # hand-checkable head
    return r, pd.Series(months)


# ------------------------------------------------------------------- labels
def test_two_sided_label_uses_the_primary_threshold_on_absolute_returns(returns):
    r, months = returns
    for key, spec in config.COMMODITIES.items():
        t, resolved = make_targets(r, months, spec)
        thr = spec.label.threshold
        assert config.TWO_SIDED_LABEL in t.columns
        assert resolved[config.TWO_SIDED_LABEL] == pytest.approx(thr)
        assert (t[config.TWO_SIDED_LABEL].values == (r.abs() > thr).astype(int).values).all()
        # every directional shock is also a two-sided shock, and crashes are only in the two-sided one
        primary = t[spec.primary_label]
        assert ((primary == 1) <= (t[config.TWO_SIDED_LABEL] == 1)).all()
        assert t[config.TWO_SIDED_LABEL].sum() >= primary.sum()
        crashes = int(((r < -thr)).sum())
        assert t[config.TWO_SIDED_LABEL].sum() == primary.sum() + crashes


def test_two_sided_label_head_is_hand_checkable(returns):
    r, months = returns
    spec = config.COMMODITIES["natgas"]                       # threshold 0.15
    t, _ = make_targets(r, months, spec)
    assert list(t[spec.primary_label].head(6)) == [1, 0, 0, 0, 0, 0]
    assert list(t[config.TWO_SIDED_LABEL].head(6)) == [1, 1, 0, 0, 0, 0]


def test_label_columns_and_descriptions(returns):
    r, months = returns
    spec = config.COMMODITIES["wheat"]
    assert set(label_columns(spec)) == set(spec.labels) == {"target_A", "target_B", "target_C", config.TWO_SIDED_LABEL}
    assert spec.labels[config.TWO_SIDED_LABEL].two_sided is True
    assert all(not spec.labels[n].two_sided for n in ("target_A", "target_B", "target_C"))
    d = label_description(spec, config.TWO_SIDED_LABEL)
    assert "|monthly return|" in d and "3.0%" in d
    assert "|" not in label_description(spec, "target_B")


def test_quantile_labels_still_come_from_training_rows_only(returns):
    r, months = returns
    spec = config.COMMODITIES["brent"]
    r2 = r.copy()
    r2[months > config.TRAIN_END] *= 10                       # only the test tail changes
    _, a = make_targets(r, months, spec)
    _, b = make_targets(r2, months, spec)
    assert a["target_C"] == b["target_C"]
    assert a[config.TWO_SIDED_LABEL] == b[config.TWO_SIDED_LABEL]


def test_volatility_regime_label_threshold_is_train_only():
    price = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.05, 120))))
    fn = volatility_label_fn(price, q=0.75)
    train = np.zeros(120, dtype=bool)
    train[:80] = True
    y = fn(train)
    assert set(np.unique(y)) <= {0, 1}
    assert y[:80].mean() == pytest.approx(0.25, abs=0.05)     # a quarter of the TRAIN rows by construction
    spike = price.copy()
    spike.iloc[100:] *= 5                                      # a wild test period must not move the threshold
    assert (fn(train)[:80] == volatility_label_fn(spike, q=0.75)(train)[:80]).all()


# ------------------------------------------------------------------ windows
def test_rolling_windows_now_start_in_2015():
    assert config.HPO_TRAIN_END == pd.Timestamp("2014-12-31")
    assert config.ROLLING_TEST_YEARS[0] == 2015 and config.ROLLING_TEST_YEARS[-1] == 2026
    w = rolling_windows(config.ROLLING_TEST_YEARS)
    assert len(w) == 12
    assert all(x.train_end < x.test_start for x in w)
    assert all(a.test_end < b.test_start for a, b in zip(w, w[1:]))
    assert w[0].test_start == pd.Timestamp("2015-01-01") and w[0].train_end == pd.Timestamp("2014-12-31")
    # every window is clean: none of them tests on data the hyperparameter search saw
    assert clean_windows(w, config.HPO_TRAIN_END) == w
    assert all(x.test_start > config.HPO_TRAIN_END for x in w)


def test_trim_windows_clips_at_the_feature_coverage_end():
    months = pd.Series(pd.date_range("2003-01-01", "2026-08-01", freq="MS"))
    w = clean_windows(rolling_windows(config.ROLLING_TEST_YEARS), config.HPO_TRAIN_END)
    trimmed = _trim_windows(w, months, pd.Timestamp("2025-05-01"))
    assert [x.idx for x in trimmed] == list(range(1, 12))          # 2015-2025, 2026 dropped
    assert trimmed[-1].test_end == pd.Timestamp("2025-05-31")
    assert sum(int(x.masks(months)[1].sum()) for x in trimmed) == 10 * 12 + 5
    # a coverage end early in a year drops that year for want of three test months
    assert [x.idx for x in _trim_windows(w, months, pd.Timestamp("2025-02-01"))] == list(range(1, 11))


def test_available_windows_needs_three_test_months():
    months = pd.Series(pd.date_range("2003-01-01", "2015-03-01", freq="MS"))
    w = rolling_windows(config.ROLLING_TEST_YEARS)
    assert [x.idx for x in available_windows(w, months)] == [1]
