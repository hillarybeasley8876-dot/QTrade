"""Run one isolated native M4/S1/MA60 historical trial with a new-buy beta limit."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
from hashlib import file_digest
from pathlib import Path
from typing import Any


BASE_FILES = {
    "src/qtrade/research/personal_p3_strategy.py": "13d51bfc13ed441189f45470dc27c18aef5014fac2b2e188504f77e326f84cff",
    "src/qtrade/research/personal_p3_execution.py": "ae8a572d1619a4de687548af7fceed3ba9f3de8451fc3e79b540c2150a4c9bb8",
}
FROZEN_INPUTS = {
    "reference_index": "c9d2557100cf0a789029de8ea6d71bad12ecb9e246effbc4cbbd765404aa7fda",
    "request": "7dd4f728f84ee94b58ec9d772af64ce1c6f28982f08057ab494c02ccb2b28788",
    "acceptance": "75ea3bd5e82d775e4bb5f35a95859bc611fb726ea96bb80a289af92e3807df69",
    "contract": "f074072944621b94eb83a28af76755562ba4bbf8083eb63bb3f34aa8e110b1a0",
    "calendar": "b1f5a2e91626657a6e88589c577b3dfbe28402140ccadb8dc6df088a3d0fa2fe",
    "etf_hfq": "96452fc881faf592af9d47b94f6afe0694b3242b9de1fd54f11bd234255a3db3",
    "stock_hfq": "cddd2cb617844438ef42eb7bfcf8079c4546c0ccad39b82dbd7d2bb0e28fe117",
}
POLICY = {
    "name": "M4_BETA60_NEW_BUY_LIMIT",
    "benchmark": "SH510300",
    "observations": 60,
    "price": "HFQ_OPEN",
    "last_price_session": "SESSION_BEFORE_EXECUTION",
    "block_when_beta_strictly_above": 1,
    "missing_beta": "FOLLOW_FROZEN_NATIVE_ADMISSION_AND_RECORD_UNKNOWN",
    "replacement_candidates": False,
    "scope": "NEW_BUYS_ONLY_AFTER_NATIVE_LOT_CHECK",
}
PROMOTION = {
    "continuous_net_pnl_must_increase": True,
    "2026_net_pnl_must_increase": True,
    "2025_net_pnl_must_remain_positive": True,
    "continuous_drawdown_must_not_increase": True,
    "drawdown_budget_fraction": "0.10",
}


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError("BETA_TRIAL_" + reason)


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def check(path: Path, expected: str) -> None:
    require(path.is_file() and not path.is_symlink() and digest(path) == expected,
            f"PIN_MISMATCH {path}")


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
        handle.write("\n")


def disjoint(output: Path, roots: list[Path]) -> None:
    require(all(not output.is_relative_to(root) and not root.is_relative_to(output)
                for root in roots), "OUTPUT_INPUT_OVERLAP")


def install(base: Path, output: Path) -> dict[str, Any]:
    """Copy the accepted source and apply only the two staged research modules."""
    base, output = base.resolve(), output.resolve()
    require(not output.exists(), "CREATE_NEW_SOURCE")
    disjoint(output, [base])
    overlay = Path(__file__).resolve().parent / "overlay"
    base_pins = {name: digest(base / name) for name in BASE_FILES}
    for name, expected in BASE_FILES.items():
        accepted = {expected}
        if name == "src/qtrade/research/personal_p3_strategy.py":
            # The same audited strategy checked out with LF.
            accepted.add("b1c96fdc23e60a367a190edb7ffc6afdce25fcc6e43341503d060d4d12408973")
        require(base_pins[name] in accepted, "BASE_SOURCE_PIN")
        check(base / name, base_pins[name])
        require((overlay / name).is_file(), "OVERLAY_FILE")
    shutil.copytree(base, output, symlinks=True)
    for name, expected in BASE_FILES.items():
        check(output / name, base_pins[name])
        shutil.copyfile(overlay / name, output / name)
    receipt = {
        "base_source": str(base),
        "base_modules": BASE_FILES,
        "base_checkout_sha256": base_pins,
        "installed_modules": {name: digest(output / name) for name in BASE_FILES},
    }
    write(output / "research-beta-overlay.json", receipt)
    return receipt


def prepare(p4: Path, source: Path, output: Path) -> dict[str, Any]:
    p4, source, output = p4.resolve(), source.resolve(), output.resolve()
    require(not output.exists(), "CREATE_NEW_TRIAL")
    reference_index = p4 / "research/reversal-repair-v3/summary-base/result.json"
    check(reference_index, FROZEN_INPUTS["reference_index"])
    reference, = (run for run in read(reference_index)["runs"] if run["model_id"] == "M4")
    baseline = Path(reference["portfolio_root"]).resolve()
    paths = {
        "reference_index": reference_index,
        "request": baseline / "request.json",
        "acceptance": baseline / "acceptance.json",
        "contract": baseline / "S1/contract.json",
        "calendar": p4 / "actions/accepted-calendar-v1.json",
        "etf_hfq": p4 / "benchmark/shared-bootstrap-v1/hfq-open.parquet",
    }
    for name in ("request", "acceptance", "contract"):
        check(paths[name], FROZEN_INPUTS[name])
    request = read(paths["request"])
    baseline_acceptance = read(paths["acceptance"])
    contract = read(paths["contract"])
    require(request["model_id"] == "M4" and request["policy_ids"] == ["S1"]
            and request["market_filter"] is True and request.get("extra_slippage_bps_per_side", 0) == 0
            and request["unknown_bucket_cap"] == "0.50", "FROZEN_M4_S1_MA60")
    require(baseline_acceptance["state"] == "COMPLETED"
            and baseline_acceptance["result_id"] == reference["acceptance_id"]
            and contract["initial_cash_cny"] == "30000"
            and contract["max_positive_positions"] == 3, "BASELINE_IDENTITY")
    sessions = request["execution_sessions"]
    require(len(sessions) == 440 and sessions[0] == "2025-01-02" and sessions[-1] == "2026-10-29",
            "FULL_SESSION_WINDOW")
    preparation = Path(request["preparation_root"]).resolve()
    paths["stock_hfq"] = preparation / "daily-inputs.parquet"
    for name, path in paths.items():
        check(path, FROZEN_INPUTS[name])
    check(preparation / "market-preparation.json", request["preparation_sha256"])
    retained_source_data = Path(read(preparation / "market-preparation.json")["source_root"]).resolve()
    retained = [
        p4, source, baseline, preparation, retained_source_data,
        Path(request["readiness_path"]).resolve().parent,
        Path(request["prediction_path"]).resolve().parent,
        Path(request["market_closes_path"]).resolve().parent,
        Path(request["corporate_actions"]["root"]).resolve(),
        Path(request["regulatory_risk"]["root"]).resolve(),
    ]
    disjoint(output, retained)
    overlay_receipt = read(source / "research-beta-overlay.json")
    require(overlay_receipt["base_modules"] == BASE_FILES
            and set(overlay_receipt["installed_modules"]) == BASE_FILES.keys(), "SOURCE_INSTALL_RECEIPT")
    source_pins = overlay_receipt["installed_modules"]
    for name, expected in source_pins.items():
        check(source / name, expected)
    source_files = dict(source_pins)
    for name in ("scripts/run_personal_worker.py", "scripts/run_personal_p3_stages.py"):
        source_files[name] = digest(source / name)
    output.mkdir()
    plan = {
        "schema_version": "qtrade.personal-historical-beta-trial.v1",
        "frozen_at": datetime.now(UTC).isoformat(),
        "output": str(output), "source": str(source), "source_sha256": source_files,
        "baseline": str(baseline), "input_paths": {key: str(path) for key, path in paths.items()},
        "input_sha256": FROZEN_INPUTS, "operator_sha256": digest(Path(__file__).resolve()),
        "read_only_roots": sorted({str(path) for path in retained}),
        "history_previously_observed": True, "model_fit_count": 0,
        "policy": POLICY, "promotion_to_forward_research": PROMOTION,
        "live_trading_enabled": False, "broker_orders_enabled": False,
        "online_auto_retraining": False,
    }
    write(output / "plan.json", plan)
    return {"plan": str(output / "plan.json"), "sha256": digest(output / "plan.json")}


def prepare_action_replay(previous: Path, actions: Path, output: Path) -> dict[str, Any]:
    previous, actions, output = (path.resolve() for path in (previous, actions, output))
    plan = read(previous)
    require(plan["schema_version"] == "qtrade.personal-historical-beta-trial.v1"
            and plan["policy"] == POLICY and plan["input_sha256"] == FROZEN_INPUTS,
            "PLAN_POLICY")
    require(previous == Path(plan["output"]) / "plan.json", "PLAN_ROOT")
    prior = previous.parent / "B/S1"
    require(read(prior / "rejection.json")["reason"] == "HELD_ACTION_SOURCE_UNKNOWN",
            "EXPECTED_PRIOR_ACTION_REJECTION")
    descriptor = read(actions)
    require(set(descriptor) == {"root", "sha256"}
            and descriptor != read(Path(plan["input_paths"]["request"]))["corporate_actions"],
            "NEW_ACTION_DESCRIPTOR")
    prefix = prior / "completed-close-prefix.json"
    require(bool(read(prefix)["positions"]), "PRIOR_COMPLETED_CLOSES")
    retained = [Path(item) for item in plan["read_only_roots"]]
    retained.extend((actions.parent, Path(descriptor["root"]).resolve(), previous.parent))
    disjoint(output, retained)
    output.mkdir()
    plan.update(
        frozen_at=datetime.now(UTC).isoformat(), output=str(output),
        operator_sha256=digest(Path(__file__).resolve()),
        read_only_roots=sorted({str(path) for path in retained}),
        action_replay={
            "previous_plan": str(previous), "previous_plan_sha256": digest(previous),
            "prefix": str(prefix), "prefix_sha256": digest(prefix),
            "actions": str(actions), "actions_sha256": digest(actions),
        },
    )
    write(output / "plan.json", plan)
    return {"plan": str(output / "plan.json"), "sha256": digest(output / "plan.json")}


def beta_from_prices(stock: Any, benchmark: Any) -> float | None:
    """Use 60 matched returns on 61 consecutive pre-execution opening prices."""
    import numpy as np

    stock, benchmark = np.asarray(stock, dtype="float64"), np.asarray(benchmark, dtype="float64")
    if any(prices.shape != (61,) or not np.isfinite(prices).all() or (prices <= 0).any()
           for prices in (stock, benchmark)):
        return None
    own = stock[1:] / stock[:-1] - 1
    market = benchmark[1:] / benchmark[:-1] - 1
    centered_market = market - market.mean()
    denominator = float(centered_market @ centered_market)
    if not math.isfinite(denominator) or denominator <= 0:
        return None
    beta = float((own - own.mean()) @ centered_market) / denominator
    return beta if math.isfinite(beta) else None


class BetaCheck:
    """Use prepared, date-matched HFQ inputs without current-open observations."""

    def __init__(self, calendar: list[str], stock_open: Any, etf_open: Any) -> None:
        self.calendar = calendar
        self.offsets = {session: offset for offset, session in enumerate(calendar)}
        self.stock_open = stock_open
        self.etf_open = etf_open

    def __call__(self, code: str, signal: str, execution: str) -> dict[str, Any]:
        offset = self.offsets[execution]
        require(offset >= 61 and self.calendar[offset - 1] == signal, "DECISION_CLOCK")
        window = self.calendar[offset - 61:offset]
        beta = None
        if code in self.stock_open.columns:
            beta = beta_from_prices(self.stock_open[code].reindex(window),
                                    self.etf_open.reindex(window))
        blocked = beta is not None and beta > 1
        return {
            "model": POLICY["name"], "blocked": blocked,
            "state": "UNKNOWN" if beta is None else ("ABOVE_ONE" if blocked else "AT_MOST_ONE"),
            "beta": beta, "signal_session": signal, "execution_session": execution,
            "first_open_session": window[0], "last_open_session": window[-1],
        }


def load_beta_check(paths: dict[str, Path], sessions: list[str]) -> BetaCheck:
    import pandas as pd
    import pyarrow.parquet as pq

    calendar = read(paths["calendar"])
    require(calendar == sorted(set(calendar)), "ACCEPTED_DATE_ORDER")
    start = calendar.index(sessions[0])
    require(start >= 61 and calendar[start:start + len(sessions)] == sessions, "ACCEPTED_TRIAL_WINDOW")
    table = pq.read_table(
        paths["stock_hfq"],
        columns=["date", "instrument", "hfq_open", "raw_valid", "adjustment_valid", "tradestatus"],
        filters=[("date", ">=", calendar[start - 61]), ("date", "<", sessions[-1])],
    ).to_pandas()
    valid = (table["raw_valid"].eq(True) & table["adjustment_valid"].eq(True)
             & table["tradestatus"].eq("1") & table["hfq_open"].gt(0))
    stock = table.loc[valid, ["date", "instrument", "hfq_open"]].pivot(
        index="date", columns="instrument", values="hfq_open",
    )
    etf = pd.read_parquet(paths["etf_hfq"])["open"]
    etf.index = etf.index.strftime("%Y-%m-%d")
    require(not etf.index.has_duplicates and etf.index.is_monotonic_increasing, "ETF_DATE_INDEX")
    require(all(session in etf.index for session in calendar[start - 61:start + len(sessions)]),
            "ETF_COVERAGE_FOR_TRIAL")
    return BetaCheck(calendar, stock, etf)


def paired_lots(rows: list[dict[str, Any]], etf_open: Any) -> dict[str, Any]:
    """Value a zero-friction ETF at each actual lot's opening times and entry cash."""
    eligible = []
    for row in rows:
        if row.get("net_price_fee_pnl_cny") is None:
            continue
        entry, exit_ = row["entry_session"], row["exit_session"]
        start, end = float(etf_open.get(entry, math.nan)), float(etf_open.get(exit_, math.nan))
        if not (math.isfinite(start) and math.isfinite(end) and start > 0 and end > 0):
            continue
        stake = float(row["entry_cost_cny"])
        eligible.append((stake, float(row["net_price_fee_pnl_cny"]), stake * (end / start - 1)))
    total_stake = math.fsum(x[0] for x in eligible)
    net = math.fsum(x[1] for x in eligible)
    etf = math.fsum(x[2] for x in eligible)
    return {
        "paired_closed_lots": len(eligible),
        "available_closed_lots": len(rows),
        "matched_entry_turnover_cny": total_stake,
        "stock_price_fee_pnl_cny_excluding_unallocated_distributions": net,
        "same_notional_and_open_times_zero_friction_etf_pnl_cny": etf,
        "net_stock_less_gross_etf_cny": net - etf,
        "stock_price_fee_return": net / total_stake if total_stake else None,
        "matched_etf_return": etf / total_stake if total_stake else None,
        "scope": "MATCHED_CLOSED_LOT_OPEN_TIMES_NOT_A_SEPARATE_PORTFOLIO",
    }


def report(plan: dict[str, Any], output: Path, etf_open: Any) -> dict[str, Any]:
    from scripts.run_personal_p3_stages import summarize_paths

    baseline, guarded = Path(plan["baseline"]), output / "B"
    comparison = output / "comparison"
    summarize_paths(
        {"runs": [
            {"model_id": "M4", "role": "A", "portfolio_root": str(baseline)},
            {"model_id": "M4-beta60", "role": "B", "portfolio_root": str(guarded)},
        ], "valid_end": "2025-12-31", "baseline_path": str(baseline / "S1"),
         "actual_fit_count": 0},
        comparison,
    )
    a_contract = read(baseline / "S1/contract.json")
    require(a_contract == read(guarded / "S1/contract.json"), "ECONOMIC_CONTRACT_CHANGED")
    compares = read(comparison / "result.json")
    metrics = {(item["role"], item["period"]): item for item in compares["metrics"]}
    sessions = read(baseline / "request.json")["execution_sessions"]
    decisions = read(guarded / "S1/decisions.json")["decisions"]
    require([row["session"] for row in decisions] == sessions, "EXACT_NATIVE_SESSION_SCOPE")
    checks = [
        {"session": row["session"], **item}
        for row in decisions
        for item in row.get("research_new_buy_checks", ())
    ]
    blocked = {(row["session"], row["instrument"]) for row in checks if row["check"]["blocked"]}
    require(not any(
        (row["session"], row["instrument"]) in blocked and row["direction"] == 1
        for row in read(guarded / "S1/execution-orders.json")["orders"]
    ), "BLOCKED_NAME_REACHED_NATIVE_BUY")
    by_year = {year: Counter(row["check"]["state"] for row in checks if row["session"][:4] == year)
               for year in ("2025", "2026")}

    def number(role: str, period: str, field: str) -> Decimal:
        return Decimal(metrics[role, period][field])

    tests = {
        "continuous_pnl_improved": number("B", "continuous", "net_profit_cny")
        > number("A", "continuous", "net_profit_cny"),
        "2026_pnl_improved": number("B", "test", "net_profit_cny") > number("A", "test", "net_profit_cny"),
        "2025_pnl_positive": number("B", "valid", "net_profit_cny") > 0,
        "drawdown_no_higher_and_within_budget": number("B", "continuous", "maximum_drawdown")
        <= number("A", "continuous", "maximum_drawdown")
        and number("B", "continuous", "maximum_drawdown") <= Decimal(PROMOTION["drawdown_budget_fraction"]),
    }
    contributions = read(comparison / "closed-fifo-contributions.json")
    concentration, matched_etf = {}, {}
    for role, model in (("A", "M4"), ("B", "M4-beta60")):
        allocation = contributions[model + ":S1:" + role]
        lot_data = allocation["rows"]
        matched_etf[role] = {
            "continuous": paired_lots(lot_data, etf_open),
            **{year: paired_lots([x for x in lot_data if x["entry_session"][:4] == year], etf_open)
               for year in ("2025", "2026")},
        }
        best = allocation["top_positive_batches"][:3]
        concentration[role] = {
            "lot_allocation_state": allocation["state"],
            "top_3_closed_price_fee_pnl_cny": str(sum(
                (Decimal(x["net_price_fee_pnl_cny"]) for x in best), Decimal(0)
            )) if allocation["state"] != "UNAVAILABLE" else None,
            "total_net_account_pnl_cny": metrics[role, "continuous"]["net_profit_cny"],
            "distribution_allocation": allocation.get("limitation"),
        }
    write(output / "beta-buy-checks.json", checks)
    result = {
        "state": "COMPLETED", "comparison": str(comparison / "result.json"),
        "plan_sha256": digest(output / "plan.json"),
        "baseline_acceptance_id": read(baseline / "acceptance.json")["result_id"],
        "guarded_acceptance_id": read(guarded / "acceptance.json")["result_id"],
        "same_execution_window": True, "same_economic_contract": True,
        "beta_buy_checks_by_year": by_year,
        "blocked_new_buy_checks": len(blocked),
        "frozen_promotion_tests": tests,
        "conclusion": "QUALIFIED_FOR_NEW_DATA_FORWARD_RESEARCH_ONLY" if all(tests.values()) else "DO_NOT_PROMOTE",
        "matched_etf_closed_lot_comparison": matched_etf, "concentration": concentration,
        "metrics": compares["metrics"], "actual_fit_count": 0,
        "historically_observed_sample": True, "live_trading_enabled": False,
        "broker_orders_enabled": False, "online_auto_retraining": False,
    }
    write(output / "result.json", result)
    return result


def execute(plan_path: Path, expected_sha256: str, *, report_only: bool = False) -> dict[str, Any]:
    plan_path = plan_path.resolve()
    check(plan_path, expected_sha256)
    plan = read(plan_path)
    require(plan["schema_version"] == "qtrade.personal-historical-beta-trial.v1"
            and plan["policy"] == POLICY and plan["input_sha256"] == FROZEN_INPUTS,
            "PLAN_POLICY")
    check(Path(__file__).resolve(), plan["operator_sha256"])
    output, source = Path(plan["output"]), Path(plan["source"])
    require(plan_path == output / "plan.json", "PLAN_ROOT")
    retained = [Path(path) for path in plan["read_only_roots"]]
    disjoint(output, retained)
    for name, expected in plan["source_sha256"].items():
        check(source / name, expected)
    paths = {name: Path(path) for name, path in plan["input_paths"].items()}
    for name, path in paths.items():
        check(path, FROZEN_INPUTS[name])
    replay = plan.get("action_replay")
    if replay is not None:
        for name in ("actions", "previous_plan", "prefix"):
            check(Path(replay[name]), replay[name + "_sha256"])
    runtime = output / ("runtime-report" if report_only else "runtime")
    runtime.mkdir()
    write(output / runtime.name / "started.json", {
        "state": "REPORTING" if report_only else "RUNNING",
        "started_at": datetime.now(UTC).isoformat(), "plan_sha256": expected_sha256,
    })
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(source), str(source / "src")]
    from scripts.run_personal_worker import isolate_environment

    require("numpy" not in sys.modules and "qtrade" not in sys.modules, "EARLY_NATIVE_IMPORT")
    isolate_environment({
        "runtime_root": str(runtime),
        "read_only_roots": [str(path) for path in retained],
        "protected_roots": [plan["baseline"]],
    }, source)
    request = read(paths["request"])
    orig_trial_pin = expected_sha256
    if replay is not None:
        request["corporate_actions"] = read(Path(replay["actions"]))
        orig_trial_pin = replay["previous_plan_sha256"]
    beta_check = load_beta_check(paths, request["execution_sessions"])
    try:
        if not report_only:
            from qtrade.research.personal_p3_execution import run_portfolios

            result = run_portfolios(
                {**request, "model_id": "M4-beta60",
                 "research_new_buy_filter": {**POLICY, "trial_plan_sha256": orig_trial_pin}},
                output / "B", new_buy_research_check=beta_check,
            )
            if replay is not None:
                previous_prefix = read(Path(replay["prefix"]))["positions"]
                replay_prefix = output / "B/S1/completed-close-prefix.json"
                positions = read(replay_prefix)["positions"]
                require(positions[:len(previous_prefix)] == previous_prefix, "REPLAY_CLOSE_PREFIX_CHANGED")
                write(output / "prefix-verification.json", {
                    "session_count": len(previous_prefix), "through": previous_prefix[-1]["session"],
                    "old_prefix_sha256": replay["prefix_sha256"], "new_prefix_sha256": digest(replay_prefix),
                    "scope": "NATIVE_COMPLETED_CLOSE_POSITIONS",
                })
            require(result["state"] == "COMPLETED", "FAILED_NATIVE_PATH")
        return report(plan, output, beta_check.etf_open)
    except Exception as error:
        prefix = output / "B/S1/completed-close-prefix.json"
        closes = read(prefix).get("positions", []) if prefix.is_file() else []
        write(runtime / "failed.json", {
            "state": "FAILED", "error_type": type(error).__name__, "message": str(error),
            "completed_native_prefix": len(closes),
            "last_confirmed_close": closes[-1]["session"] if closes else None,
        })
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    stage = sub.add_parser("install")
    stage.add_argument("--base", required=True, type=Path)
    stage.add_argument("--output", required=True, type=Path)
    frozen = sub.add_parser("prepare")
    frozen.add_argument("--p4", required=True, type=Path)
    frozen.add_argument("--source", required=True, type=Path)
    frozen.add_argument("--output", required=True, type=Path)
    retry = sub.add_parser("prepare-action-replay")
    retry.add_argument("--previous", required=True, type=Path)
    retry.add_argument("--actions", required=True, type=Path)
    retry.add_argument("--output", required=True, type=Path)
    run = sub.add_parser("run")
    run.add_argument("--plan", required=True, type=Path)
    run.add_argument("--plan-sha256", required=True)
    run.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.command == "install":
        result = install(args.base, args.output)
    elif args.command == "prepare":
        result = prepare(args.p4, args.source, args.output)
    elif args.command == "prepare-action-replay":
        result = prepare_action_replay(args.previous, args.actions, args.output)
    else:
        completed = execute(args.plan, args.plan_sha256, report_only=args.report_only)
        result = {key: completed[key] for key in ("state", "blocked_new_buy_checks", "conclusion")}
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
