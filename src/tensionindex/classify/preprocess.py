"""Train-only RobustScaler + 1%/99% winsorisation, used identically by every pipeline."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import RobustScaler


@dataclass
class ScalerClip:
    scaler: RobustScaler
    lo: np.ndarray
    hi: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Scale, clip, then impute missing values with 0 (the training median after scaling).

        Only the month-end columns can be missing (a daily series that starts late, TTF in 2017);
        every other column arrives complete, so for it this is exactly scale-and-clip.
        """
        Z = np.clip(self.scaler.transform(X), self.lo, self.hi)
        return np.where(np.isnan(Z), 0.0, Z)


def fit_scaler_clip(X_train: np.ndarray) -> ScalerClip:
    """RobustScaler and the clip bounds are fitted on the observed training values of each column
    (sklearn ignores NaN in fit), so a late-starting column is scaled by its own spread instead of
    by a run of placeholder zeros."""
    scaler = RobustScaler().fit(X_train)
    Xs = scaler.transform(X_train)
    with np.errstate(all="ignore"):
        lo, hi = np.nanpercentile(Xs, 1, axis=0), np.nanpercentile(Xs, 99, axis=0)
    return ScalerClip(scaler, np.nan_to_num(lo, nan=0.0), np.nan_to_num(hi, nan=0.0))
