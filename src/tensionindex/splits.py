"""Chronological splits and expanding rolling-origin windows."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config


@dataclass(frozen=True)
class Window:
    idx: int
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    tag: str

    def masks(self, month: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        m = pd.Series(month).values
        tr = m <= np.datetime64(self.train_end)
        te = (m >= np.datetime64(self.test_start)) & (m <= np.datetime64(self.test_end))
        return tr, te


WINDOW_TAGS = {2019: "pre-regime", 2020: "COVID", 2021: "recovery", 2022: "war regime enters TEST",
               2023: "war regime in TRAIN", 2024: "full post-war training"}


def rolling_windows(test_years=config.ROLLING_TEST_YEARS) -> list[Window]:
    out = []
    for i, y in enumerate(test_years, start=1):
        out.append(Window(i, pd.Timestamp(f"{y - 1}-12-31"), pd.Timestamp(f"{y}-01-01"),
                          pd.Timestamp(f"{y}-12-31"), WINDOW_TAGS.get(y, f"{y}")))
    return out


def clean_windows(windows: list[Window], hpo_end: pd.Timestamp = config.HPO_TRAIN_END) -> list[Window]:
    """Drop windows whose test period overlaps data used to choose hyperparameters."""
    return [w for w in windows if w.test_start > hpo_end]


def available_windows(windows: list[Window], month: pd.Series, min_test_rows: int = 3) -> list[Window]:
    return [w for w in windows if int(w.masks(month)[1].sum()) >= min_test_rows]
