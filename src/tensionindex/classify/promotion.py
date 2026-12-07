"""The per-commodity result object every downstream export reads."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config
from .rolling_origin import RollingOriginResult
from .thresholds import is_degenerate


@dataclass
class CommodityResult:
    key: str
    display: str
    label: str
    model_name: str
    method: str                        # "rolling_origin"
    model: object
    scaler_clip: object
    features: list[str]
    feat_idx: list[int] | np.ndarray
    feat_cols: list[str]
    threshold: float
    threshold_rule: str
    train_end: pd.Timestamp
    metrics: dict
    oow_months: pd.DatetimeIndex
    oow_probs: np.ndarray
    oow_labels: np.ndarray
    oow_thresholds: np.ndarray
    full_probs: np.ndarray             # model applied to every row (in-sample before train_end)
    frame_months: pd.DatetimeIndex
    imbalance: str
    windows: pd.DataFrame | None = None
    shap_importance: pd.Series | None = None
    perm_importance: pd.DataFrame | None = None
    notes: dict = field(default_factory=dict)
    calibrator: object | None = None   # Platt map of the served (last-window) model, None when raw scores are served

    def predictions_frame(self, frame: pd.DataFrame, feature_coverage_end: pd.Timestamp | None = None) -> pd.DataFrame:
        """month, commodity, price, monthly_return, actual_shock, shock_prob, predicted_shock, prob_source, split.

        ``shock_prob`` is the out-of-window probability where one exists, else the final model's
        probability (in-sample before ``train_end``, live after). ``split`` is derived from the
        served model's real training range."""
        months = pd.DatetimeIndex(frame["month"].values)
        prob = pd.Series(self.full_probs, index=months)
        thr = pd.Series(float(self.threshold), index=months)
        source = pd.Series(np.where(months <= self.train_end, "in_sample", "live"), index=months)
        if len(self.oow_months):
            oow = pd.Series(self.oow_probs, index=self.oow_months)
            oow_thr = pd.Series(self.oow_thresholds, index=self.oow_months)
            common = months.intersection(oow.index)
            prob.loc[common] = oow.loc[common]
            thr.loc[common] = oow_thr.loc[common]
            source.loc[common] = "oow"
        out = pd.DataFrame({
            "month": months.strftime("%Y-%m-01"), "commodity": self.display,
            "price": frame["price"].values, "monthly_return": frame["monthly_return"].values,
            "actual_shock": frame[self.label].values.astype(int),
            "shock_prob": prob.values, "threshold": thr.values,
            "predicted_shock": (prob.values >= thr.values).astype(int), "prob_source": source.values,
            "split": np.where(months <= self.train_end, "train", "test"),
        })
        if feature_coverage_end is not None:
            out["features_complete"] = months <= pd.Timestamp(feature_coverage_end)
        return out


def from_rolling(res: RollingOriginResult, frame: pd.DataFrame, feat_cols: list[str], spec: config.CommoditySpec,
                 *, n_boot: int = 1000, imbalance: str = "") -> CommodityResult:
    art = res.last
    full = art.model.predict_proba(art.scaler_clip.transform(frame[feat_cols].values)[:, art.feat_idx])[:, 1]
    cal = art.calibrator
    # the served numbers (predictions file, bundle threshold, dashboard) are the calibrated ones;
    # the ranking metrics inside ``metrics`` are computed on the raw scores by pooled_summary
    if cal is not None and res.probs_cal is not None:
        full, threshold = cal.apply(full), float(cal.apply(art.threshold))
        oow_probs, oow_thr = res.probs_cal, res.thresholds_cal
    else:
        cal, threshold, oow_probs, oow_thr = None, art.threshold, res.probs, res.thresholds
    metrics = res.pooled_summary(n_boot=n_boot)
    metrics.update({"commodity": spec.display, "model": f"{res.model_name} (rolling-origin W{art.window.idx})",
                    "best_label": res.label, "imbalance": imbalance, "train_end": art.train_end.strftime("%Y-%m-%d"),
                    "degenerate_on_test": is_degenerate(res.labels, res.probs, res.thresholds)})
    cr = CommodityResult(spec.key, spec.display, res.label, metrics["model"], "rolling_origin", art.model, art.scaler_clip,
                         art.features, art.feat_idx, feat_cols, threshold, res.threshold_rule, art.train_end, metrics,
                         res.months, oow_probs, res.labels, oow_thr, full, pd.DatetimeIndex(frame["month"].values),
                         imbalance, res.windows)
    cr.calibrator = cal
    return cr


