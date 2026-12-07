"""Logging helpers shared by the notebook and the CLI."""
from __future__ import annotations

import time
from contextlib import contextmanager
from datetime import datetime

from . import config


def log_msg(msg: str, *, to_file: bool = True) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}")
    if to_file:
        try:
            config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
            with open(config.LOGS_DIR / "pipeline.log", "a") as f:
                f.write(f"[{ts}] {msg}\n")
        except OSError:
            pass


@contextmanager
def timer(label: str):
    """``with timer('stage x'):`` prints elapsed seconds on exit."""
    t0 = time.time()
    log_msg(f"{label} ...")
    try:
        yield
    finally:
        log_msg(f"{label} done in {time.time() - t0:.1f}s")
