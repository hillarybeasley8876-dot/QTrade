"""Offline fixed-score research only. The native simulator owns all accounting."""

from __future__ import annotations

from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
from types import FunctionType

from qtrade.research import personal_p3_execution, personal_p3_strategy

import research_strategy


NATIVE_PINS = {
    personal_p3_strategy: "13d51bfc13ed441189f45470dc27c18aef5014fac2b2e188504f77e326f84cff",
    personal_p3_execution: "ae8a572d1619a4de687548af7fceed3ba9f3de8451fc3e79b540c2150a4c9bb8",
}


def file_pin(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def validate_source():
    for module, expected in NATIVE_PINS.items():
        accepted = {expected}
        if module is personal_p3_strategy:
            # Git checkout with LF for the same frozen source.
            accepted.add("b1c96fdc23e60a367a190edb7ffc6afdce25fcc6e43341503d060d4d12408973")
        if file_pin(module.__file__) not in accepted:
            raise ValueError(f"Research adapter expects frozen native code: {module.__name__}")


def load_expected_cny(path, expected_sha256):
    if file_pin(path) != expected_sha256:
        raise ValueError("Expected CNY artifact SHA-256 mismatch")
    with Path(path).open(encoding="utf-8") as handle:
        records = json.load(handle)["forecasts"]
    by_day = {row["signal"]: row["expected_cny"] for row in records}
    if len(by_day) != len(records):
        raise ValueError("Expected CNY artifact has duplicate signal days")

    def expected_cny(signal_session, exposure_target, candidates):
        amounts = by_day.get(signal_session, {})
        return {code: amounts[code] for code in candidates if code in amounts}

    return expected_cny


def run_replay(
    request_path, request_sha256, output, *, review_interval=None, affordability=False,
    extra_slippage=None, expected_cny=None, expected_cny_sha256=None, cash_gate=False,
):
    if os.environ.get("LIVE_TRADING_ENABLED") != "false":
        raise ValueError("LIVE_TRADING_ENABLED=false is required")
    validate_source()
    if file_pin(request_path) != request_sha256:
        raise ValueError("Frozen request SHA-256 mismatch")
    request = json.loads(Path(request_path).read_bytes())
    if request.get("policy_ids") != ["S1"] or request.get("market_filter") is not True:
        raise ValueError("Frozen S1 MA60 request required")
    if (expected_cny is None) != (expected_cny_sha256 is None):
        raise ValueError("Expected CNY callback and artifact SHA-256 must be paired")
    if extra_slippage is not None:
        request["extra_slippage_bps_per_side"] = extra_slippage
    request["profit_research_20261208"] = {
        "native_request_sha256": request_sha256,
        "strategy_sha256": file_pin(research_strategy.__file__),
        "runner_sha256": file_pin(__file__),
        "review_interval": 10 if review_interval is None else review_interval,
        "affordability_screen": affordability,
        "expected_cny_sha256": expected_cny_sha256,
        "cash_gate": cash_gate,
    }
    original = personal_p3_execution.run_portfolios
    runner = FunctionType(
        original.__code__,
        {
            **original.__globals__,
            "P3Policy": partial(
                research_strategy.P3Policy, research_review_interval=review_interval,
                research_affordability=affordability,
            ),
            "p3_contract": research_strategy.p3_contract,
            "run_p3_portfolio": partial(
                research_strategy.run_p3_portfolio, research_expected_cny=expected_cny,
                research_cash_gate=cash_gate,
            ),
        },
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    return runner(request, Path(output))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-interval", type=int, choices=[1, 5, 10])
    parser.add_argument("--affordability", action="store_true")
    parser.add_argument("--extra-slippage", type=int, choices=[0, 5, 10])
    parser.add_argument("--expected-cny-json", type=Path)
    parser.add_argument("--expected-cny-sha256")
    parser.add_argument("--cash-gate", action="store_true")
    options = parser.parse_args()
    if (options.expected_cny_json is None) != (options.expected_cny_sha256 is None):
        parser.error("--expected-cny-json and --expected-cny-sha256 must be paired")
    expected_cny = (
        None if options.expected_cny_json is None
        else load_expected_cny(options.expected_cny_json, options.expected_cny_sha256)
    )
    response = run_replay(
        options.request, options.request_sha256, options.output,
        review_interval=options.review_interval, affordability=options.affordability,
        extra_slippage=options.extra_slippage, expected_cny=expected_cny,
        expected_cny_sha256=options.expected_cny_sha256, cash_gate=options.cash_gate,
    )
    print(json.dumps({"result_id": response["result_id"], "state": response["state"]}))
