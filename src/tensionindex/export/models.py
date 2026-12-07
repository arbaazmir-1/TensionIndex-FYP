"""Model bundles: pkl files plus a JSON sidecar with features, clip bounds and train_end."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from .. import config


def save_model_bundle(cr, models_dir: Path = config.MODELS_DIR) -> list[Path]:
    models_dir.mkdir(parents=True, exist_ok=True)
    key = cr.key
    written = []
    files = {"model": f"{key}_model.pkl", "scaler": f"{key}_scaler.pkl", "features": f"{key}_feature_columns.pkl",
             "threshold": f"{key}_threshold.pkl"}
    payload = {"model": cr.model, "scaler": cr.scaler_clip.scaler, "features": list(cr.features), "threshold": float(cr.threshold)}
    for k, fname in files.items():
        joblib.dump(payload[k], models_dir / fname); written.append(models_dir / fname)
    sidecar = {"commodity": key, "model_name": cr.model_name, "method": cr.method, "label": cr.label,
               "train_end": cr.train_end.strftime("%Y-%m-%d"), "threshold": float(cr.threshold), "threshold_rule": cr.threshold_rule,
               "features": list(cr.features), "feat_cols": list(cr.feat_cols),
               "clip_lo": np.asarray(cr.scaler_clip.lo).tolist(), "clip_hi": np.asarray(cr.scaler_clip.hi).tolist(),
               "feature_coverage_end": cr.notes.get("feature_coverage_end"),
               # Platt map of the served model: the API applies it after predict_proba so its numbers
               # match the predictions file; the pickled model itself stays raw for SHAP
               "calibration": (cr.calibrator.to_dict() if getattr(cr, "calibrator", None) is not None else None)}
    p = models_dir / f"{key}_bundle.json"
    p.write_text(json.dumps(sidecar, indent=2)); written.append(p)
    return written
