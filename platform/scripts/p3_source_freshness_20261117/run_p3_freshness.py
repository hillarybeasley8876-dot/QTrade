"""Run the original P3 daily entry through the independent P08 source adapter."""

from __future__ import annotations

import argparse
import os
from functools import partial
from pathlib import Path
import sys

from p3_freshness import pin, read, require, tick


def require_shared_provider_available(plan):
    budget = read(Path(plan["data_case"]) / "vendor-budget.json")
    require(
        budget.get("schema") == "qtrade.continuous-data-wire-budget.v1"
        and budget.get("plan_sha256") == plan["data_plan_sha256"]
        and budget.get("live_trading_enabled") is False,
        "P3_SHARED_PROVIDER_BUDGET_BINDING",
    )
    require(budget.get("stopped") is False, "P3_SHARED_PROVIDER_STOPPED")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    args, remaining = parser.parse_known_args()
    require(pin(args.plan) == args.plan_sha256, "P3_FRESHNESS_PLAN_PIN")
    plan = read(args.plan)
    require(plan["schema"] == "qtrade.p08-p3-freshness-source.v1", "P3_FRESHNESS_PLAN")
    for relative, expected in plan["candidate_pins"].items():
        require(pin(args.plan.parent / relative) == expected, "P3_FRESHNESS_SOURCE_PIN")
    source = Path(plan["original_source_root"])
    for relative, expected in plan["original_source_pins"].items():
        require(pin(source / relative) == expected, "P3_FROZEN_SOURCE_PIN")
    require(pin(plan["original_config"]) == plan["original_config_sha256"], "P3_CONFIG_PIN")
    config_args = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    config_args.add_argument("--config", type=Path, required=True)
    config, _ = config_args.parse_known_args(remaining)
    require(config.config.resolve() == Path(plan["original_config"]).resolve(), "P3_CONFIG_PATH")
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(source), str(source / "src"), str(plan["original_vendor_root"])]
    from scripts.run_personal_worker import isolate_environment

    runtime = args.plan.parent / "daily-dependency-runtime"
    runtime.mkdir(exist_ok=True)
    isolate_environment({"runtime_root": str(runtime),
                         "read_only_roots": plan["read_only_roots"],
                         "protected_roots": plan["protected_roots"]}, source)
    os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      NUMEXPR_NUM_THREADS="2", LIVE_TRADING_ENABLED="false")
    from qtrade.research import dynamic_pool, personal_p3_daily
    from scripts import run_personal_p3_daily

    collect = partial(
        personal_p3_daily.collect_batch,
        before_login=partial(require_shared_provider_available, plan),
    )
    from qtrade.research.personal_alternate_close import run_source_tick

    def ordinary_tick(value):
        return tick(value, plan, personal_p3_daily, dynamic_pool, collector=collect)

    run_personal_p3_daily.tick = lambda value: run_source_tick(
        value, ordinary_tick, personal_p3_daily, plan["alternate_close"]
    )
    sys.argv = [str(source / "scripts/run_personal_p3_daily.py"), *remaining]
    run_personal_p3_daily.main()


if __name__ == "__main__":
    main()
