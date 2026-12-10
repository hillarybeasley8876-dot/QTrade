"""Exercise the isolated guard through real native Qlib's continuous account."""

import json

import pytest
from test_personal_contract import risk_scenario, software_contract
from test_personal_native_execution import market as market
from test_personal_native_execution import native as native

from qtrade.research.personal.exchange import native_source_fingerprint
from qtrade.research.personal_p3_execution import run_portfolios
from qtrade.research.personal_p3_strategy import P3Policy, p3_contract, run_p3_portfolio


def execute(case, *, name, new_buy_research_check=None):
    parent = software_contract(
        native_source_sha256=native_source_fingerprint(),
        risk=risk_scenario(single_stock_cap="0.20"),
    )
    policy = P3Policy("S1")
    result = run_p3_portfolio(
        policy=policy,
        provider_root=case.provider,
        calendar=case.sessions,
        execution_sessions=case.sessions[1:23],
        instruments=case.codes,
        quotes=case.quotes,
        scores=case.scores,
        eligibility=case.eligibility,
        themes={},
        contract=p3_contract(parent, policy, unknown_bucket_cap="0.50"),
        output=case.root / name,
        theme_budget_mode="C0_UNKNOWN_ALL_NAMES_CORRELATED",
        new_buy_research_check=new_buy_research_check,
    )
    assert result["cash_shares_nav_cost_turnover_reconciled"] is True
    return case.root / name


def read(root, name, key):
    return json.loads((root / name).read_text())[key]


def test_existing_native_request_cannot_advertise_an_unbound_guard(tmp_path):
    with pytest.raises(ValueError, match="P3_RESEARCH_NEW_BUY_FILTER_BINDING"):
        run_portfolios({"research_new_buy_filter": {"name": "test"}}, tmp_path / "not-created")
    with pytest.raises(ValueError, match="P3_RESEARCH_NEW_BUY_FILTER_BINDING"):
        run_portfolios({}, tmp_path / "not-created", new_buy_research_check=lambda *_: {"blocked": False})
    assert not (tmp_path / "not-created").exists()


def test_beta_gate_keeps_rank_and_respects_existing_holding_exits(market):
    case = market()
    a = execute(case, name="baseline")
    first_date = case.sessions[1]
    first = [order for order in read(a, "execution-orders.json", "orders")
             if order["session"] == first_date and order["direction"] == 1]
    assert [order["instrument"] for order in first] == case.codes[:3]

    blocked_code = case.codes[2]
    check_calls = []

    def guard(code, signal, session):
        assert case.sessions.index(signal) + 1 == case.sessions.index(session)
        check_calls.append((code, signal, session))
        return {"blocked": code == blocked_code, "state": "TEST_BETA_CHECK"}

    b = execute(case, name="beta", new_buy_research_check=guard)
    a_first, b_first = [read(root, "decisions.json", "decisions")[0] for root in (a, b)]
    assert a_first["score_selected_before_affordability"] == b_first["score_selected_before_affordability"]
    assert {"instrument": blocked_code, "reason": "RESEARCH_NEW_BUY_FILTER"} in b_first["exclusions"]
    assert len(b_first["research_new_buy_checks"]) == 3
    b_orders = read(b, "execution-orders.json", "orders")
    assert all(order["instrument"] != blocked_code or order["direction"] != 1 for order in b_orders)
    assert [order for order in b_orders if order["session"] == first_date] == first[:2]
    assert any(order["direction"] == 0 and order["instrument"] == case.codes[0]
               and order["exit_reason"] == "RANK_REPLACEMENT" for order in b_orders)
    assert all(code not in case.codes[3:] for code, _, day in check_calls if day == first_date)
