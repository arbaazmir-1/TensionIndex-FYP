"""Expanding-window (rolling-origin) retraining and pooled out-of-window evaluation."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from .. import config
from ..splits import Window
from .calibration import MIN_CAL_POSITIVES, PlattCalibrator, fit_platt
from .metrics import bootstrap_test_ci, classification_summary, safe_pr_auc, safe_roc_auc
from .models import ROLLING_BUILDERS
from .oof import pooled_oof_probs
from .preprocess import ScalerClip, fit_scaler_clip
from .selection import rf_topk
from .thresholds import threshold_alert_budget, threshold_base_rate_matched, threshold_causal_quantile


@dataclass
class WindowArtifacts:
    window: Window
    model: object
    scaler_clip: ScalerClip
    feat_idx: np.ndarray
    features: list[str]
    train_end: pd.Timestamp
    threshold: float
    n_train: int
    n_train_pos: int
    calibrator: PlattCalibrator | None = None   # Platt map fitted on this window's training OOF predictions


@dataclass
class RollingOriginResult:
    commodity: str
    label: str
    model_name: str
    windows: pd.DataFrame                       # per-window summary rows
    probs: np.ndarray                           # pooled out-of-window probabilities
    labels: np.ndarray
    months: pd.DatetimeIndex
    window_id: np.ndarray                       # which window produced each pooled row
    thresholds: np.ndarray                      # per-row threshold (per-window rule) or constant
    artifacts: dict[int, WindowArtifacts] = field(default_factory=dict)
    threshold_rule: str = ""
    train_base_rates: np.ndarray | None = None  # per-row base rate of ITS window's training rows
    train_oof_pr: dict[int, float] = field(default_factory=dict)   # window -> training OOF PR-AUC
    probs_cal: np.ndarray | None = None         # per-window Platt-calibrated probabilities (served numbers)
    thresholds_cal: np.ndarray | None = None    # the per-row thresholds mapped into the calibrated space

    @property
    def calibration_summary(self) -> dict | None:
        """How the probabilities were calibrated (None when the run kept the raw scores)."""
        if self.probs_cal is None:
            return None
        cals = [a.calibrator for a in self.artifacts.values() if a.calibrator is not None]
        return {"method": PlattCalibrator.METHOD, "fitted_on": "training out-of-fold predictions of each window",
                "min_positives": MIN_CAL_POSITIVES, "windows_total": int(len(cals)),
                "windows_calibrated": int(sum(1 for c in cals if c.fitted)),
                "note": "ranking metrics (ROC, PR-AUC, F1, flags) use the raw scores; Brier, log loss and ECE the calibrated probabilities"}

    def calibrated_prob_metrics(self) -> dict:
        """Probabilistic scores on the calibrated probabilities plus the calibrated threshold.

        The Platt map is monotone inside each window, so the ranking metrics and every flag are
        identical on raw and calibrated scores; only the probability scale, and with it Brier,
        log loss, ECE and the recalibration slope, changes.
        """
        if self.probs_cal is None:
            return {"calibration": None}
        thr_cal = float(np.median(self.thresholds_cal)) if len(self.thresholds_cal) else 0.5
        s = classification_summary(self.labels, self.probs_cal, thr_cal, base_rate_ref=self.train_base_rates)
        out = {k: s[k] for k in ("test_brier", "test_brier_skill", "test_log_loss", "test_cal_slope", "test_cal_intercept", "test_ece")}
        out.update({"threshold": thr_cal, "calibration": self.calibration_summary})
        return out

    @property
    def mean_train_oof_pr_auc(self) -> float:
        """Mean PR-AUC of the pooled TRAINING out-of-fold predictions across windows.

        Label-free on the test rows by construction, which is why the classify stage may use it
        to choose between candidate models without touching the out-of-window data.
        """
        v = [x for x in self.train_oof_pr.values() if np.isfinite(x)]
        return float(np.mean(v)) if v else float("nan")

    @property
    def last(self) -> WindowArtifacts:
        return self.artifacts[max(self.artifacts)]

    @property
    def preds(self) -> np.ndarray:
        return (self.probs >= self.thresholds).astype(int)

    def pooled_summary(self, n_boot: int = 1000, block: int | None = 6) -> dict:
        """Pooled out-of-window metrics. The Brier skill score and the alert budget are
        referenced to each row's own training-window base rate when one was recorded."""
        thr = float(np.median(self.thresholds)) if len(self.thresholds) else 0.5
        s = classification_summary(self.labels, self.probs, thr, base_rate_ref=self.train_base_rates)
        # F1/precision/recall must use the per-row thresholds
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
        p = self.preds
        s.update({"test_f1": float(f1_score(self.labels, p, zero_division=0)),
                  "test_prec": float(precision_score(self.labels, p, zero_division=0)),
                  "test_rec": float(recall_score(self.labels, p, zero_division=0)),
                  "test_acc": float(accuracy_score(self.labels, p)), "flag_rate": float(p.mean()),
                  "threshold": thr, "threshold_rule": self.threshold_rule,
                  "n_windows": int(len(self.windows)), "oow_months": int(len(self.labels)), "oow_positives": int(self.labels.sum()),
                  "train_oof_pr_auc": self.mean_train_oof_pr_auc,
                  "test_start": self.months.min().strftime("%Y-%m-%d"), "test_end": self.months.max().strftime("%Y-%m-%d")})
        ci = bootstrap_test_ci(self.labels, self.probs, self.thresholds, n_boot=n_boot, block=block)
        s.update({f"test_{k}_lo": v[0] for k, v in ci.items()})
        s.update({f"test_{k}_hi": v[1] for k, v in ci.items()})
        cal = self.calibrated_prob_metrics()
        if cal.get("calibration") is not None:
            s["raw_test_brier_skill"], s["threshold_raw"] = s["test_brier_skill"], thr
            # the headline ranks the raw per-window scores; the served history is the calibrated vector,
            # whose pooled ranking differs across windows, so both are published
            s["served_test_roc"], s["served_test_pr"] = safe_roc_auc(self.labels, self.probs_cal), safe_pr_auc(self.labels, self.probs_cal)
        s.update(cal)
        return s


def run_rolling_origin(frame: pd.DataFrame, feat_cols: list[str], label: np.ndarray, windows: list[Window], *,
                       commodity: str, label_name: str, model_name: str, params: dict, top_k: int = 30,
                       threshold_rule: str = "causal_oow_quantile",
                       label_fn: Callable[[np.ndarray], np.ndarray] | None = None, collect_train_oof: bool = False,
                       calibrate: bool = True, seed: int = config.RANDOM_STATE, verbose: bool = True) -> RollingOriginResult:
    """Per window: train-only ScalerClip, RF top-k features, fixed-spec model with window-specific
    imbalance weight, out-of-window probabilities. The threshold is the per-window
    ``threshold_causal_quantile`` (default: the top training-base-rate share of the scores already
    produced before the window, so no score of the window itself sets its threshold).

    ``label_fn(train_mask) -> full label array`` recomputes a label per window from train rows
    only (the volatility-regime label). ``collect_train_oof`` adds the pooled
    5-fold training out-of-fold PR-AUC per window, the label-free score the classify stage
    selects candidate models with; the rf_topk screen is re-fitted inside every fold so the
    held-out rows never choose their own features. ``calibrate`` (default) fits a Platt map per window on those
    same training OOF predictions and returns the calibrated probabilities alongside the raw
    scores; it is off when no OOF predictions are collected."""
    month = frame["month"]
    X_all = frame[feat_cols].values
    builder = ROLLING_BUILDERS[model_name]
    probs, labs, months, wid, thrs, rows, arts, brs = [], [], [], [], [], [], {}, []
    probs_cal, thrs_cal = [], []
    train_oof, seen = {}, []           # seen: out-of-window scores of the windows already scored
    for w in windows:
        tr, te = w.masks(month)
        if te.sum() == 0:
            continue
        y_all = label_fn(tr) if label_fn is not None else label
        ytr, yte = y_all[tr], y_all[te]
        if len(np.unique(ytr)) < 2:
            rows.append({"window": w.idx, "tag": w.tag, "train_end": str(w.train_end.date()), "skipped": "single-class train"})
            continue
        sc = fit_scaler_clip(X_all[tr])
        Xtr, Xte = sc.transform(X_all[tr]), sc.transform(X_all[te])
        fi = rf_topk(Xtr, ytr, k=top_k, seed=seed)
        Xtr_s, Xte_s = Xtr[:, fi], Xte[:, fi]
        if model_name == "XGBoost":
            spw = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
            model = builder(params, spw)
        else:
            model = builder(params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(Xtr_s, ytr)
            p_te = model.predict_proba(Xte_s)[:, 1]
            need_oof = collect_train_oof or threshold_rule in ("base_rate_matched_train_oof", "causal_oow_quantile")
            py, pp = (pooled_oof_probs(model, Xtr, ytr, n_splits=5, smote_applied=False, select_k=top_k)
                      if need_oof else (None, None))
        if need_oof:
            train_oof[w.idx] = safe_pr_auc(py, pp) if len(py) else float("nan")
        # Platt map on the TRAINING OOF predictions only (identity when the window has too few
        # training positives); monotone, so the ranking and the flags below are unchanged by it
        # (a window whose training OOF is empty, e.g. one or two training positives, keeps an identity
        # map so the calibrated arrays stay aligned with the raw ones and the run stays calibrated)
        if calibrate and need_oof:
            cal = fit_platt(pp, py) if (py is not None and len(py)) else PlattCalibrator(n=0, n_pos=int(ytr.sum()))
        else:
            cal = None
        train_base_rate = float(ytr.mean())
        if threshold_rule == "base_rate_matched_train_oof":
            thr_w, rule = threshold_base_rate_matched(py, pp), threshold_rule
        elif threshold_rule == "causal_oow_quantile":
            hist = np.concatenate(seen) if seen else (pp if pp is not None else np.array([]))
            thr_w, rule = threshold_causal_quantile(hist, train_base_rate), threshold_rule
        else:
            thr_w, rule = threshold_alert_budget(p_te, train_base_rate), "alert_budget_train_base_rate"
        seen.append(p_te)
        probs.append(p_te); labs.append(yte); months.append(month.values[te]); wid.append(np.full(len(yte), w.idx))
        thrs.append(np.full(len(yte), thr_w)); brs.append(np.full(len(yte), train_base_rate))
        if cal is not None:
            probs_cal.append(cal.apply(p_te)); thrs_cal.append(np.full(len(yte), float(cal.apply(thr_w))))
        arts[w.idx] = WindowArtifacts(w, model, sc, fi, [feat_cols[j] for j in fi], w.train_end, thr_w, int(tr.sum()), int(ytr.sum()),
                                      calibrator=cal)
        roc = safe_roc_auc(yte, p_te) if len(np.unique(yte)) > 1 else float("nan")
        pr = safe_pr_auc(yte, p_te) if len(np.unique(yte)) > 1 else float("nan")
        rows.append({"window": w.idx, "tag": w.tag, "train_end": str(w.train_end.date()),
                     "test": f"{w.test_start.date()} -> {w.test_end.date()}", "n_test": int(te.sum()), "n_pos": int(yte.sum()),
                     "n_train": int(tr.sum()), "train_pos": int(ytr.sum()), "roc": roc, "pr": pr, "threshold": thr_w,
                     "train_base_rate": train_base_rate, "train_oof_pr": train_oof.get(w.idx),
                     "crossings": int((p_te >= thr_w).sum()), "calibrated": (bool(cal.fitted) if cal is not None else None)})
        if verbose:
            print(f"  [{commodity} W{w.idx} {w.tag}] train->{w.train_end.date()} ({int(tr.sum())} rows, {int(ytr.sum())} pos) "
                  f"test {int(te.sum())} rows {int(yte.sum())} pos ROC={roc:.3f} PR={pr:.3f} thr={thr_w:.2f}")
    if not probs:
        raise RuntimeError(f"{commodity}: no evaluable rolling windows")
    calibrated = len(probs_cal) == len(probs) and len(probs_cal) > 0
    return RollingOriginResult(commodity, label_name, model_name, pd.DataFrame(rows), np.concatenate(probs),
                               np.concatenate(labs), pd.DatetimeIndex(np.concatenate(months)), np.concatenate(wid),
                               np.concatenate(thrs), arts, rule, np.concatenate(brs), train_oof,
                               probs_cal=np.concatenate(probs_cal) if calibrated else None,
                               thresholds_cal=np.concatenate(thrs_cal) if calibrated else None)


def volatility_label_fn(price: pd.Series, q: float = 0.75) -> Callable[[np.ndarray], np.ndarray]:
    """Label = 1 when |log return| exceeds the TRAIN-window q-quantile."""
    lr = np.log(price.clip(lower=1e-9) / price.shift(1).clip(lower=1e-9)).abs().values

    def fn(train_mask: np.ndarray) -> np.ndarray:
        thr = float(np.nanquantile(lr[train_mask], q))
        return np.where(np.isnan(lr), 0, (lr > thr).astype(int))
    return fn
