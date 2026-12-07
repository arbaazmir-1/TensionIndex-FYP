"""The object that carries every artefact between stages."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .. import config


@dataclass
class PipelineContext:
    run: config.RunConfig = field(default_factory=config.RunConfig)

    # data stage
    raw: dict[str, Any] = field(default_factory=dict)          # brent_monthly, acled_monthly, emdat_monthly, pink, henry_hub, eu_storage, wheat_extra, exog{...}
    data_errors: dict[str, str] = field(default_factory=dict)
    vintages: dict[str, Any] = field(default_factory=dict)

    # features stage
    base_frame: pd.DataFrame | None = None                     # Brent frame before cleaning
    df_clean: pd.DataFrame | None = None
    feature_cols_all: list[str] = field(default_factory=list)
    frames: dict[str, pd.DataFrame] = field(default_factory=dict)      # per commodity (incl. brent -> df_clean)
    feat_cols: dict[str, list[str]] = field(default_factory=dict)
    label_thresholds: dict[str, dict] = field(default_factory=dict)

    # later stages
    hpo: dict[str, Any] = field(default_factory=dict)
    forecasting: pd.DataFrame | None = None
    walkforward: dict[str, pd.DataFrame] = field(default_factory=dict)
    live_forecasts: dict[str, Any] = field(default_factory=dict)
    granger: pd.DataFrame | None = None
    gti: pd.DataFrame | None = None
    results: dict[str, Any] = field(default_factory=dict)
    figures: list[dict] = field(default_factory=list)
    notes: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    def price_series(self, key: str) -> pd.Series:
        """Monthly price series (month-indexed) exactly as the models see it: the commodity
        frame after the first month (whose return is undefined) is dropped. Falls back to
        the raw series when the features stage has not run."""
        if key in self.frames:
            f = self.frames[key]
            return f.set_index("month")["price"].dropna().astype(float).rename("price")
        if key == "brent":
            s = self.raw["brent_monthly"]
        else:
            s = self.raw["pink"].set_index("month")[key]
        return s.dropna().astype(float).iloc[1:].rename("price")

    # ------------------------------------------------------------------
    def save(self, path: Path = config.DATA_PROC / "context.joblib") -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        if self.df_clean is not None:
            self.df_clean.to_csv(config.DATA_PROC / "df_clean.csv", index=False)
        for k, f in self.frames.items():
            if k != "brent":
                f.to_csv(config.DATA_PROC / f"{k}_frame.csv", index=False)
        return path

    @classmethod
    def load(cls, path: Path = config.DATA_PROC / "context.joblib") -> "PipelineContext":
        return joblib.load(path)

    def summary(self) -> dict:
        return {
            "raw": sorted(self.raw),
            "data_errors": self.data_errors,
            "df_clean": None if self.df_clean is None else [len(self.df_clean), len(self.feature_cols_all)],
            "frames": {k: [len(v), len(self.feat_cols.get(k, []))] for k, v in self.frames.items()},
            "stages_done": sorted(self.notes.get("stages_done", [])),
        }

    def mark(self, stage: str) -> None:
        done = set(self.notes.get("stages_done", []))
        done.add(stage)
        self.notes["stages_done"] = sorted(done)


def dump_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (pd.Timestamp,)):
        return o.strftime("%Y-%m-%d")
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    return str(o)
