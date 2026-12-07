"""Model zoo and Optuna search spaces."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .. import config
from .metrics import logistic_kwargs

INTERNALLY_BALANCED = {"BalancedRandomForestClassifier"}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    cls: type
    space: Callable            # trial -> dict of tuned params
    fixed: Callable            # (smote_applied, y_train) -> dict of fixed params


def _cw(smote):
    return None if smote else "balanced"


def _spw(smote, y):
    if smote:
        return 1.0
    return max(float((y == 0).sum()) / max(float((y == 1).sum()), 1.0), 1.0)


MODEL_SPECS: dict[str, ModelSpec] = {
    "LogisticRegression": ModelSpec("LogisticRegression", LogisticRegression,
        lambda t: {"C": t.suggest_float("C", 1e-3, 10.0, log=True), "solver": t.suggest_categorical("solver", ["lbfgs", "saga"])},
        lambda s, y: {"class_weight": _cw(s), "max_iter": 1000, "random_state": config.RANDOM_STATE}),
    "RandomForest": ModelSpec("RandomForest", RandomForestClassifier,
        lambda t: {"n_estimators": t.suggest_int("n_estimators", 50, 300), "max_depth": t.suggest_int("max_depth", 3, 15),
                   "min_samples_split": t.suggest_int("min_samples_split", 2, 10)},
        lambda s, y: {"class_weight": _cw(s), "random_state": config.RANDOM_STATE, "n_jobs": -1}),
    "ExtraTrees": ModelSpec("ExtraTrees", ExtraTreesClassifier,
        lambda t: {"n_estimators": t.suggest_int("n_estimators", 50, 300), "max_depth": t.suggest_int("max_depth", 3, 15),
                   "min_samples_split": t.suggest_int("min_samples_split", 2, 10), "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10)},
        lambda s, y: {"class_weight": _cw(s), "random_state": config.RANDOM_STATE, "n_jobs": -1}),
    "XGBoost": ModelSpec("XGBoost", xgb.XGBClassifier,
        lambda t: {"n_estimators": t.suggest_int("n_estimators", 50, 300), "max_depth": t.suggest_int("max_depth", 3, 8),
                   "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                   "subsample": t.suggest_float("subsample", 0.6, 1.0), "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0)},
        lambda s, y: {"scale_pos_weight": _spw(s, y), "random_state": config.RANDOM_STATE, "n_jobs": -1, "verbosity": 0, "eval_metric": "logloss"}),
    "LightGBM": ModelSpec("LightGBM", lgb.LGBMClassifier,
        lambda t: {"n_estimators": t.suggest_int("n_estimators", 50, 300), "max_depth": t.suggest_int("max_depth", 3, 8),
                   "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True), "num_leaves": t.suggest_int("num_leaves", 15, 63)},
        lambda s, y: {"class_weight": _cw(s), "random_state": config.RANDOM_STATE, "n_jobs": -1, "verbose": -1}),
    "CatBoost": ModelSpec("CatBoost", CatBoostClassifier,
        lambda t: {"iterations": t.suggest_int("iterations", 50, 200), "depth": t.suggest_int("depth", 3, 8),
                   "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True), "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1e-3, 10.0, log=True)},
        lambda s, y: {"auto_class_weights": (None if s else "Balanced"), "random_seed": config.RANDOM_STATE, "verbose": 0}),
    "HistGradBoost": ModelSpec("HistGradBoost", HistGradientBoostingClassifier,
        lambda t: {"max_iter": t.suggest_int("max_iter", 100, 400), "max_depth": t.suggest_int("max_depth", 3, 12),
                   "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True), "min_samples_leaf": t.suggest_int("min_samples_leaf", 5, 40)},
        lambda s, y: {"class_weight": _cw(s), "random_state": config.RANDOM_STATE}),
    "BalancedRF": ModelSpec("BalancedRF", BalancedRandomForestClassifier,
        lambda t: {"n_estimators": t.suggest_int("n_estimators", 50, 300), "max_depth": t.suggest_int("max_depth", 3, 15),
                   "min_samples_split": t.suggest_int("min_samples_split", 2, 10), "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10)},
        lambda s, y: {"random_state": config.RANDOM_STATE, "n_jobs": -1}),
    "LogisticNet": ModelSpec("LogisticNet", LogisticRegression,
        lambda t: {"C": t.suggest_float("C", 1e-3, 10.0, log=True), "l1_ratio": t.suggest_float("l1_ratio", 0.0, 1.0)},
        lambda s, y: {"solver": "saga", "class_weight": _cw(s), "max_iter": 2000, "random_state": config.RANDOM_STATE}),
}
FAST_MODELS = ("LogisticRegression", "RandomForest", "XGBoost", "HistGradBoost")
#: the model zoo searched when a caller asks for "every model"
DEFAULT_MODELS = ("LogisticRegression", "RandomForest", "ExtraTrees", "XGBoost", "LightGBM",
                  "CatBoost", "HistGradBoost", "BalancedRF")


def build_model(name: str, tuned: dict, *, smote_applied: bool, y_train):
    spec = MODEL_SPECS[name]
    params = {**tuned, **spec.fixed(smote_applied, y_train)}
    if name == "LogisticNet":
        params.update(logistic_kwargs(C=params.pop("C", 1.0), l1_ratio=params.pop("l1_ratio", 0.5)))
    return spec.cls(**params)


def build_xgb_rolling(params: dict, scale_pos_weight: float):
    """Rolling-origin XGBoost: fixed tuned params + window-specific scale_pos_weight."""
    p = {k: v for k, v in params.items() if k != "scale_pos_weight"}
    return xgb.XGBClassifier(**p, scale_pos_weight=scale_pos_weight, eval_metric="logloss",
                             random_state=config.RANDOM_STATE, n_jobs=-1, verbosity=0)


def build_hgb_rolling(params: dict, class_weight="balanced"):
    """Rolling-origin HistGradientBoosting with class_weight='balanced'."""
    p = {k: v for k, v in params.items() if k not in ("class_weight", "random_state")}
    return HistGradientBoostingClassifier(**p, class_weight=class_weight, random_state=config.RANDOM_STATE)


def build_logisticnet_rolling(params: dict, class_weight="balanced"):
    """Rolling-origin elastic-net logistic regression: the regularised linear counterweight to
    the boosted trees. ``C`` and ``l1_ratio`` come from the HPO store; everything else is fixed
    (saga, balanced classes, 2000 iterations) so only the penalty is tuned."""
    p = {k: v for k, v in params.items() if k not in ("C", "l1_ratio", "class_weight", "random_state",
                                                      "penalty", "solver", "max_iter")}
    return LogisticRegression(**p, **logistic_kwargs(C=params.get("C", 1.0), l1_ratio=params.get("l1_ratio", 0.5)),
                              solver="saga", class_weight=class_weight, max_iter=2000,
                              random_state=config.RANDOM_STATE)


ROLLING_BUILDERS = {"XGBoost": build_xgb_rolling, "HistGradBoost": build_hgb_rolling,
                    "LogisticNet": build_logisticnet_rolling}
#: candidate pairs evaluated head to head in the classify stage (boosting vs regularised linear)
LINEAR_CANDIDATE = "LogisticNet"


