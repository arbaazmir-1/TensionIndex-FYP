"""Prediction exports with ``split`` and ``prob_source`` columns."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import config


def build_all_predictions(ctx) -> pd.DataFrame:
    frames = []
    cov = ctx.notes.get("feature_coverage_end")
    for key, cr in ctx.results.items():
        f = cr.predictions_frame(ctx.frames[key], feature_coverage_end=pd.Timestamp(cov) if cov else None)
        f.insert(0, "year_month", f["month"])           # YYYY-MM-01
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    return out


def write_predictions(ctx, out_dir: Path = config.PREDICTIONS) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    allp = build_all_predictions(ctx)
    paths = [out_dir / "all_commodities_predictions.csv"]
    allp.to_csv(paths[0], index=False)
    brent = allp[allp.commodity == config.COMMODITIES["brent"].display]
    if len(brent):
        leg = brent.rename(columns={"month": "date", "actual_shock": "actual", "shock_prob": "probability", "predicted_shock": "predicted"})
        leg[["date", "actual", "probability", "predicted", "monthly_return", "split", "prob_source"]].to_csv(out_dir / "predictions.csv", index=False)
        paths.append(out_dir / "predictions.csv")
    return paths
