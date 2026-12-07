"""The hyperparameter search must refuse to "tune" on a sample that cannot rank trials, and the
fallback must prefer the pooled search over the preset."""
import numpy as np

from tensionindex.classify import hpo


def test_all_negative_sample_is_uninformative_and_skips_the_search():
    y = np.zeros(140, dtype=int)
    rep = hpo.tuning_sample_report(y)
    assert rep["informative"] is False and rep["n_pos"] == 0
    assert "no shock month" in rep["reason"]
    X = np.random.default_rng(0).normal(size=(140, 5))
    res = hpo.run_hpo(X, y, model_names=["HistGradBoost", "LogisticNet"], n_trials=3)
    assert set(res) == {"HistGradBoost", "LogisticNet"}
    assert all(v["params"] is None and v["informative"] is False and v["n_trials"] == 0 for v in res.values())


def test_too_few_positives_is_uninformative():
    y = np.zeros(140, dtype=int)
    y[[10, 50, 90, 130]] = 1
    rep = hpo.tuning_sample_report(y)
    assert rep["informative"] is False and rep["n_pos"] == 4
    assert "only 4 shock months" in rep["reason"]


def test_informative_sample_runs_the_search():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(160, 4))
    y = (X[:, 0] + 0.5 * rng.normal(size=160) > 1.0).astype(int)
    rep = hpo.tuning_sample_report(y)
    assert rep["informative"] is True and rep["n_val_pos"] >= hpo.MIN_VALIDATION_POSITIVES
    res = hpo.run_hpo(X, y, model_names=["LogisticNet"], n_trials=2)
    r = res["LogisticNet"]
    assert r["informative"] is True and r["params"] and r["cv_pr_auc"] > 0 and r["n_trials"] == 2


def test_resolve_fallbacks_prefers_pooled_then_preset_and_keeps_input():
    reason = {"reason": "no shock month in the tuning sample"}
    store = {"natgas": {"provenance": {}, "models": hpo.uninformative_results(["HistGradBoost", "LogisticNet"], reason)},
             "pooled": {"provenance": {}, "models": {"HistGradBoost": {"params": {"max_depth": 4}, "cv_pr_auc": 0.4,
                                                                        "informative": True}}}}
    out, notes = hpo.resolve_fallbacks(store, ["natgas"], "pooled")
    hgb, lin = out["natgas"]["models"]["HistGradBoost"], out["natgas"]["models"]["LogisticNet"]
    assert hgb["params"] == {"max_depth": 4} and hgb["fallback_from"] == "pooled" and hgb["fallback_cv_pr_auc"] == 0.4
    assert lin["params"] == hpo.FALLBACK_PARAMS["LogisticNet"] and lin["fallback_from"] == "preset"
    assert len(notes) == 2 and all("natgas" in n for n in notes)
    assert store["natgas"]["models"]["HistGradBoost"]["params"] is None
    assert hpo.params_for(out, "natgas", "HistGradBoost") == {"max_depth": 4}


def test_resolve_fallbacks_refreshes_borrowed_params_and_leaves_own_search_alone():
    store = {"natgas": {"models": {"HistGradBoost": {"params": {"max_depth": 9}, "fallback_from": "pooled", "reason": "x"}}},
             "brent": {"models": {"XGBoost": {"params": {"max_depth": 5}, "cv_pr_auc": 0.41, "informative": True}}},
             "pooled": {"models": {"HistGradBoost": {"params": {"max_depth": 4}, "informative": True}}}}
    out, notes = hpo.resolve_fallbacks(store, ["natgas", "brent"], "pooled")
    assert out["natgas"]["models"]["HistGradBoost"]["params"] == {"max_depth": 4}
    assert out["brent"]["models"]["XGBoost"] == store["brent"]["models"]["XGBoost"]
    assert len(notes) == 1


def test_record_carries_version_and_sample():
    rep = hpo.tuning_sample_report(np.zeros(20, dtype=int))
    st = hpo.record({}, "natgas", hpo.uninformative_results(["HistGradBoost"], rep), train_end="2014-12-31",
                    label="target_A", smote_applied=False, n_features=0, source="test", sample=rep)
    prov = st["natgas"]["provenance"]
    assert prov["hpo_version"] == hpo.HPO_VERSION and prov["tuning_sample"]["n_pos"] == 0
