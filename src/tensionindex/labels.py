"""Shock labels from monthly returns.

``target_A``/``target_B`` are fixed directional thresholds, ``target_C`` is the training-rows q90,
and ``target_abs`` is the two-sided twin of the commodity's primary label: the same threshold
applied to |monthly return|, so a crash counts as a shock too.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def label_columns(spec: config.CommoditySpec) -> tuple[str, ...]:
    """Every label column ``make_targets`` writes for ``spec``.

    Callers that build a feature matrix must subtract these from the feature list: the frame
    assembly concatenates the label frame onto the commodity frame, so a label left in the
    feature list would be a direct leak of the target.
    """
    return tuple(spec.labels)


def make_targets(returns: pd.Series, month: pd.Series, spec: config.CommoditySpec,
                 train_end: pd.Timestamp = config.TRAIN_END) -> tuple[pd.DataFrame, dict]:
    """target_A/B from fixed thresholds, target_C from the TRAINING-rows q90,
    target_abs from |return| against the primary label's threshold.

    Returns (frame of int labels aligned with ``returns``, resolved thresholds dict).
    """
    out = pd.DataFrame(index=returns.index)
    resolved = {}
    train_mask = pd.Series(month.values, index=returns.index) <= train_end
    for name, ls in spec.labels.items():
        series = returns.abs() if ls.two_sided else returns
        if ls.threshold is not None:
            thr = float(ls.threshold)
        else:
            thr = float(series[train_mask].quantile(ls.quantile))
        out[name] = (series > thr).astype(int)
        resolved[name] = thr
    return out, resolved


def label_series(frame: pd.DataFrame, spec: config.CommoditySpec, name: str,
                 train_end: pd.Timestamp = config.TRAIN_END) -> np.ndarray:
    """The label column as ints, recomputed from ``monthly_return`` when the frame lacks it.

    A context cached before a label existed still has the returns it is defined from, so a new
    label never forces a full features re-run just to be evaluated.
    """
    if name in frame.columns:
        return frame[name].to_numpy().astype(int)
    ls = spec.labels[name]
    r = pd.to_numeric(frame["monthly_return"], errors="coerce")
    series = r.abs() if ls.two_sided else r
    if ls.threshold is not None:
        thr = float(ls.threshold)
    else:
        train = pd.Series(pd.DatetimeIndex(frame["month"].values) <= pd.Timestamp(train_end), index=series.index)
        thr = float(series[train].quantile(ls.quantile))
    return (series > thr).fillna(False).to_numpy().astype(int)


def label_description(spec: config.CommoditySpec, name: str | None = None, resolved: dict | None = None) -> str:
    ls = spec.labels[name or spec.primary_label]
    side = "|monthly return|" if ls.two_sided else "monthly return"
    if ls.threshold is not None:
        return f"{ls.name}: {side} > {ls.threshold:.1%}"
    q = resolved.get(ls.name) if resolved else None
    tail = f" (= {q:.1%} on training rows)" if q is not None else ""
    return f"{ls.name}: {side} above the training-period {ls.quantile:.0%} quantile{tail}"
