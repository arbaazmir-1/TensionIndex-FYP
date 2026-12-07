"""Per-window Platt calibration: repairs the probability scale, never the ranking or the flags."""
import numpy as np

from tensionindex.classify.calibration import MIN_CAL_POSITIVES, PlattCalibrator, fit_platt


def _overconfident(rng, n=300, base=0.2):
    y = (rng.random(n) < base).astype(int)
    z = 3.0 * (y - base) + rng.normal(0, 1.5, n)      # informative logits, far too spread out
    p = 1.0 / (1.0 + np.exp(-4.0 * z))                 # pushed toward 0 and 1
    return y, p


def test_platt_improves_brier_and_keeps_ranking_and_flags():
    rng = np.random.default_rng(0)
    y, p = _overconfident(rng)
    cal = fit_platt(p, y)
    assert cal.fitted and cal.a > 0 and cal.n == 300 and cal.n_pos == int(y.sum())
    q = cal.apply(p)
    assert np.mean((q - y) ** 2) < np.mean((p - y) ** 2)
    assert np.all(np.diff(q[np.argsort(p, kind="stable")]) >= 0)   # monotone map: ranking preserved
    thr = float(np.quantile(p, 0.8))
    assert np.array_equal(p >= thr, q >= float(cal.apply(thr)))     # same flags with the mapped threshold


def test_identity_when_too_few_positives():
    rng = np.random.default_rng(1)
    p = rng.random(100)
    y = np.zeros(100, dtype=int)
    y[: MIN_CAL_POSITIVES - 1] = 1
    cal = fit_platt(p, y)
    assert cal.fitted is False and np.allclose(cal.apply(p), p)


def test_dict_roundtrip_and_apply():
    cal = PlattCalibrator(a=0.7, b=-0.3, fitted=True, n=50, n_pos=10)
    d = cal.to_dict()
    assert d["method"] == "platt_train_oof"
    back = PlattCalibrator.from_dict(d)
    assert back == cal
    assert np.isclose(float(back.apply(0.5)), 1.0 / (1.0 + np.exp(0.3)))
    assert PlattCalibrator.from_dict(None) is None
