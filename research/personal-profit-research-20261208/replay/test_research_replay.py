"""Native Qlib contracts over synthetic data only."""

import json
from decimal import Decimal

import pandas as pd
import pytest

from test_personal_contract import risk_scenario, software_contract
from test_personal_native_execution import market as market
from test_personal_native_execution import native as native

from qtrade.research import personal_p3_strategy as original
from qtrade.research.personal.exchange import native_source_fingerprint

import research_strategy as research
from run_research_replay import validate_source


def run_case(case, name, implementation=research, *, interval=None, affordability=False, **kwargs):
    policy = implementation.P3Policy("S1", market_filter=True, **(
        {"research_review_interval": interval, "research_affordability": affordability}
        if implementation is research else {}
    ))
    parent = software_contract(
        native_source_sha256=native_source_fingerprint(),
        risk=risk_scenario(single_stock_cap="0.20"),
    )
    closes = pd.Series(100.0, index=pd.bdate_range(end=case.days[-1], periods=110))
    implementation.run_p3_portfolio(
        policy=policy, market_closes=closes, provider_root=case.provider,
        calendar=case.sessions, execution_sessions=case.sessions[1:24], instruments=case.codes,
        quotes=case.quotes, scores=case.scores, eligibility=case.eligibility, themes={},
        contract=implementation.p3_contract(parent, policy, unknown_bucket_cap="0.50"),
        output=case.root / name, theme_budget_mode="C0_UNKNOWN_ALL_NAMES_CORRELATED", **kwargs,
    )
    return case.root / name


def load(folder, name, key):
    return json.loads((folder / name).read_bytes())[key]


def test_default_research_copy_preserves_native_artifact_bytes(market):
    validate_source()
    case = market()
    archived = run_case(case, "original", original)
    copied = run_case(case, "copy")
    for name in ("contract.json", "positions.json", "decisions.json", "execution-orders.json",
                 "accounting.json", "fifo.json", "risk.json"):
        assert (archived / name).read_bytes() == (copied / name).read_bytes(), name


def test_affordability_screen_retains_score_order_and_uses_native_fills(market):
    expensive = {
        ("SH600000", offset, field): 160.0
        for offset in range(25) for field in ("open", "high", "low", "close", "vwap")
    }
    case = market(expensive)
    base = run_case(case, "original", original)
    screened = run_case(case, "screen", affordability=True)
    base_first = load(base, "decisions.json", "decisions")[0]
    first = load(screened, "decisions.json", "decisions")[0]
    assert first["score_selected_before_affordability"] == base_first["score_selected_before_affordability"]
    assert first["score_selected_after_affordability"] == case.codes[1:4]
    evidence = first["affordability_screen"]
    assert evidence[0]["state"] == "PRIOR_RAW_LOT_AND_FEES_UNAFFORDABLE"
    assert evidence[0]["limiting_caps"] == ["slot"]
    assert Decimal(evidence[0]["one_lot_with_fees_cny"]) > Decimal(evidence[0]["budget_cny"])
    assert [row["instrument"] for row in evidence if row.get("selected")] == case.codes[1:4]
    orders = load(screened, "execution-orders.json", "orders")
    first_buys = [row["instrument"] for row in orders if row["session"] == case.sessions[1] and row["direction"] == 1]
    assert first_buys == case.codes[1:4]


@pytest.mark.parametrize("interval", [10, 5, 1])
def test_cadence_uses_single_historical_session_axis_and_original_holding_age(market, interval):
    case = market()
    run = run_case(case, "cadence", interval=interval)
    decisions = load(run, "decisions.json", "decisions")
    assert [row["session"] for row in decisions if row["rebalance"]] == case.sessions[1:24:interval]
    assert [row["signal_session"] for row in decisions] == case.sessions[:23]
    descriptor = json.loads((run / "contract.json").read_bytes())
    assert (descriptor["rebalance_sessions"], descriptor["normal_min_holding_sessions"],
            descriptor["normal_max_holding_sessions"], descriptor["max_positive_positions"]) == (interval, 5, 20, 3)
    orders = load(run, "execution-orders.json", "orders")
    first_exit = next(order for order in orders if order["direction"] == 0)
    assert case.sessions.index(first_exit["session"]) - 1 >= 5


def test_incomplete_estimates_disable_gate_and_complete_estimates_keep_stable_ties(market):
    case = market()
    base = run_case(case, "original", original)

    def incomplete(signal, exposure, candidates):
        return {candidates[0]: -1}

    fallback = run_case(case, "fallback", research_expected_cny=incomplete, research_cash_gate=True)
    assert (base / "execution-orders.json").read_bytes() == (fallback / "execution-orders.json").read_bytes()
    incomplete_audit = load(fallback, "decisions.json", "decisions")[0]["research_expected_cny"]
    assert not incomplete_audit["cash_gate_applied_to_estimates"]

    def complete(signal, exposure, candidates):
        assert signal in case.sessions and exposure == Decimal("0.50")
        return {code: -1 if index in {5, 6} else -2 for index, code in enumerate(candidates)}

    reranked = run_case(case, "ranked", research_expected_cny=complete)
    gated = run_case(case, "gate", research_expected_cny=complete, research_cash_gate=True)
    rank_audit = load(reranked, "decisions.json", "decisions")[0]["research_expected_cny"]
    assert rank_audit["reranked_eligible_top20"][:3] == [case.codes[5], case.codes[6], case.codes[0]]
    assert load(reranked, "execution-orders.json", "orders")
    assert not load(gated, "execution-orders.json", "orders")
