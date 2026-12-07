"""Command line entry point: ``python -m tensionindex <command>``."""
from __future__ import annotations

import argparse
import json
import sys

from . import config


def _add_run_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--stage", default="all", help="comma-separated stage names or 'all'")
    p.add_argument("--fast", action="store_true", help="fewer HPO trials / bootstraps, smaller ARIMA grid")
    p.add_argument("--no-cache", action="store_true", help="ignore data/processed/context.joblib")
    p.add_argument("--refresh-gie", action="store_true", help="re-fetch EU gas storage from the GIE API")
    p.add_argument("--commodity", default=",".join(config.COMMODITY_KEYS))


def cmd_list_stages(_args) -> int:
    from .pipeline.stages import DEPENDS, STAGES
    for s in STAGES:
        deps = ", ".join(DEPENDS[s]) or "-"
        print(f"{s:14s} depends on: {deps}")
    return 0


def _load_ctx(args):
    from .pipeline.context import PipelineContext
    run = config.RunConfig(fast=args.fast, from_cache=not args.no_cache,
                           refresh_gie=args.refresh_gie, commodities=tuple(args.commodity.split(",")))
    path = config.DATA_PROC / "context.joblib"
    if run.from_cache and path.exists():
        ctx = PipelineContext.load(path)
        ctx.run = run
    else:
        ctx = PipelineContext(run=run)
    return ctx


def cmd_run(args) -> int:
    from .pipeline import stages
    config.ensure_dirs()
    ctx = _load_ctx(args)
    stage_names = [s.strip() for s in args.stage.split(",")]
    ctx = stages.run(stage_names, ctx)
    print(json.dumps(ctx.summary(), indent=2, default=str))
    return 0


def cmd_data_freshness(_args) -> int:
    from .data.freshness import report
    print(report())
    return 0


def cmd_refresh_data(args) -> int:
    from .data.refresh import refresh
    results = refresh(sources=None if args.source == "all" else args.source.split(","), dry_run=args.dry_run)
    print(json.dumps(results, indent=2, default=str))
    return 0 if all(r.get("ok", False) for r in results.values()) else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="tensionindex", description="TensionIndex pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="run pipeline stages"); _add_run_flags(pr); pr.set_defaults(fn=cmd_run)
    pl = sub.add_parser("list-stages"); pl.set_defaults(fn=cmd_list_stages)
    pf = sub.add_parser("data-freshness", help="report the last month of every raw source"); pf.set_defaults(fn=cmd_data_freshness)
    prd = sub.add_parser("refresh-data", help="download refreshed public sources into data/raw")
    prd.add_argument("--source", default="all"); prd.add_argument("--dry-run", action="store_true")
    prd.set_defaults(fn=cmd_refresh_data)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
