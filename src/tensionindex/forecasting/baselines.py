"""Naive benchmarks every forecast must be compared against."""
from __future__ import annotations

import numpy as np


def naive(train: np.ndarray, h: int) -> np.ndarray:
    """Last observed value repeated."""
    return np.full(h, float(train[-1]))


def drift(train: np.ndarray, h: int) -> np.ndarray:
    """Last value plus the average historical change per step."""
    n = len(train)
    if n < 2:
        return naive(train, h)
    slope = (float(train[-1]) - float(train[0])) / (n - 1)
    return float(train[-1]) + slope * np.arange(1, h + 1)


def seasonal_naive(train: np.ndarray, h: int, m: int = 12) -> np.ndarray:
    """Value from the same month one seasonal cycle earlier."""
    if len(train) < m:
        return naive(train, h)
    last = np.asarray(train[-m:], dtype=float)
    return np.array([last[i % m] for i in range(h)])


BASELINES = {"naive": naive, "drift": drift, "seasonal_naive": seasonal_naive}


def insample_naive_mae(train: np.ndarray) -> float:
    """Scale for MASE: mean absolute one-step naive error over the training sample."""
    t = np.asarray(train, dtype=float)
    return float(np.mean(np.abs(np.diff(t)))) if len(t) > 1 else float("nan")
