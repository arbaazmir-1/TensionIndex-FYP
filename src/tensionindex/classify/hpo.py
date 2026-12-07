"""Optuna hyperparameter search with chronological CV and a JSON store so the tuned
parameters carry provenance.

The search only runs when the tuning sample can inform it. A sample with fewer than
``MIN_TUNING_POSITIVES`` shock months, or with fewer than ``MIN_VALIDATION_POSITIVES`` of them
inside the validation folds, scores every trial the same, and Optuna then returns its first
random trial as the "best" one. Natural gas is the live example: no monthly move above 15%
before 2015, so an unguarded search on rows to 2014-12 produced a depth-12 boosted model whose
probabilities were all 0 or 1. Such a commodity borrows the parameters of the pooled
three-commodity search, tuned on the same clean period, or falls back to a conservative
pre-registered preset; the store records which, and the manifest shows it.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import optuna
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import TimeSeriesSplit

from .. import config
from .metrics import safe_pr_auc
from .models import DEFAULT_MODELS, FAST_MODELS, INTERNALLY_BALANCED, MODEL_SPECS, build_model
from .selection import rf_topk

optuna.logging.set_verbosity(optuna.logging.WARNING)


#: bumped whenever the search rule changes, so a cached store tuned under an older rule is re-tuned
HPO_VERSION = "3"          # 3: rf_topk screen inside the CV folds; strict (leak-free) features
#: minimum shock months in the tuning sample, and inside its validation folds, for a search to run
MIN_TUNING_POSITIVES = 5
MIN_VALIDATION_POSITIVES = 3
POOLED_FALLBACK_KEY = "pooled"

#: conservative presets, used only when neither the commodity's own search nor the pooled search
#: is informative: shallow trees, a small learning rate, wide leaves, a mild elastic net
FALLBACK_PARAMS: dict[str, dict] = {
    "HistGradBoost": {"max_iter": 150, "max_depth": 3, "learning_rate": 0.05, "min_samples_leaf": 20},
    "XGBoost": {"n_estimators": 150, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8},
    "LogisticNet": {"C": 1.0, "l1_ratio": 0.5},
}


def tuning_sample_report(y, n_splits: int = 5) -> dict:
    """Say whether ``y`` can inform a chronological-CV search.

    Counts the positives overall and inside the validation folds whose training part holds both
    classes (the only folds ``safe_cv_score`` can score). ``informative`` is False when either
    count is below its minimum; ``reason`` explains why in words the manifest can show.
    """
    y = np.asarray(y).astype(int)
    n_pos = int(y.sum())
    val_pos, scorable = 0, 0
    if len(y) > n_splits:
        for tr, va in TimeSeriesSplit(n_splits=n_splits).split(y):
            if len(np.unique(y[tr])) < 2:
                continue
            scorable += 1
            val_pos += int(y[va].sum())
    informative = n_pos >= MIN_TUNING_POSITIVES and val_pos >= MIN_VALIDATION_POSITIVES
    if informative:
        reason = None
    elif n_pos == 0:
        reason = "no shock month in the tuning sample"
    elif n_pos < MIN_TUNING_POSITIVES:
        reason = f"only {n_pos} shock months in the tuning sample (minimum {MIN_TUNING_POSITIVES})"
    else:
        reason = (f"only {val_pos} shock months inside the scorable validation folds "
                  f"(minimum {MIN_VALIDATION_POSITIVES})")
    return {"n_rows": int(len(y)), "n_pos": n_pos, "n_val_pos": val_pos, "n_scorable_folds": scorable,
            "informative": bool(informative), "reason": reason}


def safe_cv_score(model, X, y, cv, *, smote_applied: bool, fold_cols: list | None = None) -> float:
    """Mean PR-AUC over TimeSeriesSplit folds; SMOTE (if selected) applied INSIDE each fold to
    the original chronological rows only; single-class folds score 0. ``fold_cols`` holds the
    feature columns screened on each fold's training rows (see ``run_hpo``)."""
    scores = []
    ib = type(model).__name__ in INTERNALLY_BALANCED
    for i, (tr, va) in enumerate(cv.split(X)):
        if len(np.unique(y[tr])) < 2:
            scores.append(0.0)
            continue
        try:
            cols = fold_cols[i] if fold_cols is not None else np.arange(X.shape[1])
            Xf, yf = X[tr][:, cols], y[tr]
            if smote_applied and not ib and int(yf.sum()) >= 6:
                Xf, yf = SMOTE(random_state=config.RANDOM_STATE, k_neighbors=min(5, int(yf.sum()) - 1)).fit_resample(Xf, yf)
            model.fit(Xf, yf)
            scores.append(safe_pr_auc(y[va], model.predict_proba(X[va][:, cols])[:, 1]))
        except Exception:
            scores.append(0.0)
    return float(np.mean(scores)) if scores else 0.0


def uninformative_results(names, report: dict) -> dict:
    """Store entries for candidates whose search was skipped; ``resolve_fallbacks`` fills ``params``."""
    return {name: {"params": None, "cv_pr_auc": None, "n_trials": 0, "informative": False,
                   "reason": report.get("reason")} for name in names}


def run_hpo(X, y, *, model_names=None, n_trials: int = 60, smote_applied: bool = False,
            n_splits: int = 5, seed: int = config.RANDOM_STATE, fast: bool = False,
            sample_report: dict | None = None, select_k: int | None = None) -> dict:
    """Return {model_name: {'params': tuned, 'cv_pr_auc': best_value, 'n_trials': n, 'informative': True}}.

    When the tuning sample cannot inform the search (see ``tuning_sample_report``) no study is
    run and every candidate comes back with ``params`` None and ``informative`` False.

    ``select_k`` screens the top-k features (rf_topk) on each fold's training rows, once per fold
    and shared by every trial, instead of on the whole sample before the search: a screen that has
    seen the validation folds inflates every trial's score.
    """
    names = list(model_names or (FAST_MODELS if fast else DEFAULT_MODELS))
    report = sample_report or tuning_sample_report(y, n_splits)
    if not report["informative"]:
        return uninformative_results(names, report)
    cv = TimeSeriesSplit(n_splits=n_splits)
    fold_cols = None
    if select_k is not None and X.shape[1] > select_k:
        fold_cols = [rf_topk(X[tr], y[tr], k=select_k, seed=seed) if len(np.unique(y[tr])) > 1 else np.arange(X.shape[1])
                     for tr, _ in cv.split(X)]
    out = {}
    for name in names:
        spec = MODEL_SPECS[name]

        def objective(trial, spec=spec):
            tuned = spec.space(trial)
            model = build_model(spec.name, tuned, smote_applied=smote_applied, y_train=y)
            return safe_cv_score(model, X, y, cv, smote_applied=smote_applied, fold_cols=fold_cols)

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False, catch=(Exception,))
        if study.best_trial is None:
            continue
        out[name] = {"params": dict(study.best_params), "cv_pr_auc": float(study.best_value),
                     "n_trials": int(n_trials), "informative": True}
    return out


def resolve_fallbacks(store: dict, commodities, pooled_key: str = POOLED_FALLBACK_KEY) -> tuple[dict, list[str]]:
    """Fill the parameters of every candidate whose own search was uninformative.

    Preference order: the pooled search's parameters for the same model family (tuned on the same
    clean period across all commodities), then ``FALLBACK_PARAMS``. Entries already borrowed from
    the pooled search are refreshed so a re-run pooled search propagates. Returns a new store and
    one message per fallback applied; the input is left untouched.
    """
    store = json.loads(json.dumps(store))
    notes: list[str] = []
    pooled_models = store.get(pooled_key, {}).get("models", {})
    for key in commodities:
        for name, entry in store.get(key, {}).get("models", {}).items():
            if entry.get("params") is not None and entry.get("fallback_from") != "pooled":
                continue
            why = entry.get("reason") or "uninformative own search"
            pooled = pooled_models.get(name, {})
            if pooled.get("params") is not None and pooled.get("informative", True):
                entry.update({"params": dict(pooled["params"]), "fallback_from": "pooled", "cv_pr_auc": None,
                              "fallback_cv_pr_auc": pooled.get("cv_pr_auc")})
                notes.append(f"{key}: {name} parameters borrowed from the pooled search ({why})")
            elif name in FALLBACK_PARAMS:
                entry.update({"params": dict(FALLBACK_PARAMS[name]), "fallback_from": "preset", "cv_pr_auc": None})
                notes.append(f"{key}: {name} parameters from the conservative preset ({why})")
    return store, notes


# ---------------------------------------------------------------------------
def load_hpo_store(path: Path = config.METRICS / "hpo_params.json") -> dict:
    if Path(path).exists():
        with open(path) as f:
            return json.load(f)
    return {}


def save_hpo_store(store: dict, path: Path = config.METRICS / "hpo_params.json") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(store, f, indent=2)


def params_for(store: dict, commodity: str, model: str) -> dict | None:
    return store.get(commodity, {}).get("models", {}).get(model, {}).get("params")


def record(store: dict, commodity: str, results: dict, *, train_end: str, label: str, smote_applied: bool,
           n_features: int, source: str, sample: dict | None = None) -> dict:
    store = dict(store)
    store[commodity] = {
        "provenance": {"train_end": train_end, "label": label, "smote_applied": smote_applied,
                       "n_features": n_features, "source": source, "date": datetime.now().strftime("%Y-%m-%d"),
                       "hpo_version": HPO_VERSION, "tuning_sample": sample},
        "models": results,
    }
    return store
