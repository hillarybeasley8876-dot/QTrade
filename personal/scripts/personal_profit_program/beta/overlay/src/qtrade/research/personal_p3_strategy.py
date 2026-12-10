"""P3 research policy over the retained personal native execution pipeline.

Source/gap audit: personal.portfolio already supplies RAW lots, FIFO, daily risk
and expiry, account/action bridges and source checks. This adapted strategy only
changes the review cadence and position budgets. Its call-local runner reuses
the original SimulatorExecutor/Account and never mutates module globals.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields, replace
from decimal import Decimal
from functools import partial
from importlib import import_module
from types import FunctionType
from typing import Any

from qtrade.research.personal import portfolio as original_portfolio
from qtrade.research.personal.contract import PersonalContract, mainboard_code
from qtrade.research.personal.exchange import personal_order
from qtrade.research.personal.fees import affordable_raw_shares, require
from qtrade.research.personal.portfolio import _theme_labels, mainboard_eligible


@dataclass(frozen=True)
class P3Policy:
    policy_id: str = "S0"
    extra_slippage_bps_per_side: int = 0
    market_filter: bool = False

    def __post_init__(self) -> None:
        require(self.policy_id in {"S0", "S1", "S2"}, "P3_POLICY")
        require(
            type(self.extra_slippage_bps_per_side) is int
            and self.extra_slippage_bps_per_side in {0, 5, 10},
            "P3_SLIPPAGE_STRESS",
        )
        require(type(self.market_filter) is bool, "P3_MARKET_FILTER")

    @property
    def slots(self) -> int:
        return 3 if self.policy_id == "S1" else 5

    @property
    def review_interval_sessions(self) -> int:
        return 20 if self.policy_id == "S2" else 10

    @property
    def target_entry_exposure(self) -> str:
        return "0.50"

    @property
    def slippage_bps_per_side(self) -> int:
        return 5 + self.extra_slippage_bps_per_side

    def descriptor(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "schema_version": "qtrade.personal-p3-policy.v1",
            "slots": self.slots,
            "review_interval_sessions": self.review_interval_sessions,
            "target_entry_exposure": self.target_entry_exposure,
            "slippage_bps_per_side": self.slippage_bps_per_side,
            "slippage_status": "RESEARCH_ASSUMPTION_PARENT_HAD_ZERO_SLIPPAGE",
            "normal_min_hold_sessions": 5,
            "normal_max_hold_sessions": 20,
            "daily_risk_and_expiry": True,
            "same_session_rebuy": False,
            "p2_cost_gate": False,
            "p2_rank_buffer": False,
            "budget_rule": "PRIOR_NAV_TARGET_DIVIDED_BY_SLOTS_RESERVE_FEES_AND_SLIPPAGE",
            "cash_rule": "PRIOR_CONFIRMED_CASH_NO_PLANNED_SELL_PROCEEDS",
            "market_rule": "PRIOR_KNOWN_BROAD_INDEX_CLOSE_MA60_50_OR_25"
            if self.market_filter
            else None,
        }


@dataclass(frozen=True)
class P3Contract(PersonalContract):
    """Separate version keeps the old five-session contract closed."""

    def __post_init__(self) -> None:
        require(self.purpose == "PERSONAL_P3_RESEARCH", "P3_CONTRACT_PURPOSE")
        require(self.topk == self.max_positive_positions and self.topk in {3, 5}, "P3_SLOTS")
        require(self.rebalance_sessions in {10, 20}, "P3_REVIEW_INTERVAL")
        values = {field.name: getattr(self, field.name) for field in fields(PersonalContract)}
        PersonalContract(
            **{
                **values,
                "purpose": "SOFTWARE_VALIDATION_ONLY",
                "rebalance_sessions": 5,
                "max_positive_positions": 5,
            }
        )
        require(self.risk.gross_equity_cap == "0.50", "P3_GROSS_CAP")
        require(self.fees.status == self.risk.status == "RESEARCH_SCENARIO", "P3_SCENARIOS")

    def descriptor(self) -> dict[str, Any]:
        return {
            "schema_version": "qtrade.personal-p3-economic-contract.v1",
            **asdict(self),
            "historical_pit_certified": False,
            "broker_fee_verified": False,
            "risk_recovery": "EXPLICIT_HUMAN_ACTION_AND_SUCCESSFUL_RECONCILIATION",
            "risk_high_water_reset": False,
            "data_pause_policy": "P3_CONFIRMED_HALT_FRESH_SOURCE_AND_ACCOUNT_RECONCILIATION_V1",
            "live_trading_enabled": False,
        }


def p3_contract(
    parent: PersonalContract, policy: P3Policy, *, unknown_bucket_cap: str
) -> P3Contract:
    """Record the caller's explicit unknown-theme risk choice in the contract."""
    require(unknown_bucket_cap in {"0.30", "0.50"}, "P3_EXPLICIT_UNKNOWN_BUCKET_CAP")
    values = {field.name: getattr(parent, field.name) for field in fields(PersonalContract)}
    return P3Contract(
        **{
            **values,
            "purpose": "PERSONAL_P3_RESEARCH",
            "max_positive_positions": policy.slots,
            "topk": policy.slots,
            "rebalance_sessions": policy.review_interval_sessions,
            "risk": replace(
                parent.risk,
                gross_equity_cap="0.50",
                single_stock_cap="0.20",
                correlated_theme_cap=unknown_bucket_cap,
            ),
        }
    )


def market_target(closes: Any, signal_session: str) -> Decimal:
    """Only prior-known observations enter the one fixed optional MA60 rule."""
    import pandas as pd

    require(
        closes is not None
        and not closes.index.has_duplicates
        and closes.index.is_monotonic_increasing,
        "P3_MARKET_HISTORY",
    )
    prior = closes.loc[: pd.Timestamp(signal_session)].tail(60)
    require(
        len(prior) == 60
        and str(prior.index[-1].date()) == signal_session
        and all(math.isfinite(float(value)) and float(value) > 0 for value in prior),
        "P3_MARKET_MA60_PRIOR_KNOWN_REQUIRED",
    )
    return Decimal("0.50") if float(prior.iloc[-1]) >= float(prior.mean()) else Decimal("0.25")


def build_strategy(
    *,
    policy: P3Policy,
    review_anchor_session: str,
    market_closes: Any = None,
    mark_only_sessions: frozenset[str] = frozenset(),
    contract: PersonalContract,
    scores: Any,
    quotes: Any,
    eligibility: dict[tuple[str, str], dict[str, Any]],
    themes: dict[tuple[str, str], dict[str, Any]],
    exchange: Any,
    decisions: list[dict[str, Any]],
    valuation: Any = None,
    theme_budget_mode: str = "STRICT_ASOF_THEME_EVIDENCE",
    action_evidence: Any = None,
    settlement_evidence: Any = None,
    source_audit: Any = None,
    holding_policy: Any = None,
    regulatory_guard: Any = None,
    new_buy_research_check: Callable[[str, str, str], dict[str, Any]] | None = None,
) -> Any:
    Base = import_module("qlib.contrib.strategy.signal_strategy").BaseSignalStrategy
    TradeDecisionWO = import_module("qlib.backtest.decision").TradeDecisionWO

    class PersonalFiveStockStrategy(Base):
        def generate_trade_decision(self, execute_result: Any = None) -> Any:
            step = self.trade_calendar.get_trade_step()
            start, end = self.trade_calendar.get_step_time(step)
            prior, _ = self.trade_calendar.get_step_time(step, shift=1)
            session, signal_session = str(start.date()), str(prior.date())
            current = self.trade_position
            if source_audit is not None:
                held_halt = source_audit.before_session(
                    session,
                    current,
                    action_evidence,
                    getattr(exchange, "action_bridge", None),
                    holding_policy,
                )
                if held_halt:
                    exchange.risk_state.pause_data("CONFIRMED_HELD_HALT_BOUNDED_STALE_MARK")
            if settlement_evidence is not None:
                from qtrade.research.personal.delisting import NativeSettlementBridge

                if getattr(exchange, "settlement_bridge", None) is None:
                    exchange.settlement_bridge = NativeSettlementBridge(
                        current,
                        exchange.ledger,
                        settlement_evidence,
                        contract.native_source_sha256,
                        list(exchange.ledger.offsets),
                    )
                exchange.settlement_bridge.begin_session(session)
            if action_evidence is not None:
                from qtrade.research.personal.corporate_actions import EntitlementBook
                from qtrade.research.personal.native_actions import NativeActionBridge

                if getattr(exchange, "action_bridge", None) is None:
                    exchange.action_bridge = NativeActionBridge(
                        current,
                        EntitlementBook(
                            action_evidence,
                            list(exchange.ledger.offsets),
                            price_basis="RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES",
                        ),
                        contract.native_source_sha256,
                        quote_basis="RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES",
                        ledger=exchange.ledger,
                    )
                exchange.action_bridge.begin_session(session)
            exchange.begin_session(session, current)
            held = exchange.ledger.names()
            expired = {
                code: sum(
                    lot.quantity
                    for lot in exchange.ledger.lots[code]
                    if exchange.ledger.offsets[session] - exchange.ledger.offsets[lot.entry_session]
                    >= contract.normal_max_holding_sessions
                )
                for code in held
            }
            expired = {code: qty for code, qty in expired.items() if qty}
            row: dict[str, Any] = {
                "session": session,
                "signal_session": signal_session,
                "contract_id": contract.identity,
                "held_names": sorted(held),
                "cash_basis": "PRIOR_CONFIRMED_CASH_NO_PLANNED_SELL_PROCEEDS",
                "risk_accepts_new": exchange.risk_state.accepts_new_risk,
                "rebalance": (
                    exchange.ledger.offsets[session]
                    - exchange.ledger.offsets[review_anchor_session]
                )
                % policy.review_interval_sessions
                == 0,
                "p3_policy": policy.descriptor(),
                "same_session_rebuy_forbidden": True,
                "reserved_names": sorted(set(exchange.reservations.values())),
                "normal_max_exit_due_raw": expired,
                "orders": [],
                "exclusions": [],
            }
            if regulatory_guard is not None:
                require(
                    exchange.regulatory_guard is regulatory_guard,
                    "REGULATORY_STRATEGY_EXCHANGE_BINDING",
                )
                row.update(
                    regulatory_guard_id=regulatory_guard.identity,
                    regulatory_checks=[],
                    regulatory_ranked_mainboard_candidates=[],
                )
            decisions.append(row)
            if session in mark_only_sessions:
                row["mark_only"] = True
                row["exclusions"].append({"reason": "NO_PROSPECTIVE_INTENT_MARK_ONLY"})
                return TradeDecisionWO([], self)
            # Risk exits are evaluated every daily session, including non-rebalance
            # days, and bypass the normal five-day minimum while retaining T+1.
            risk_exit = exchange.risk_state.halted
            if not risk_exit and not row["rebalance"] and not expired:
                return TradeDecisionWO([], self)
            try:
                prior_scores = scores.xs(prior.normalize(), level="datetime")
            except KeyError:
                prior_scores = None
            if prior_scores is None and not risk_exit and not expired:
                row["exclusions"].append({"reason": "NO_PRIOR_SIGNAL"})
                return TradeDecisionWO([], self)
            regular_rebalance = row["rebalance"] and prior_scores is not None and not risk_exit
            ranked = (
                []
                if not regular_rebalance
                else sorted(
                    [
                        (str(code), float(score))
                        for code, score in prior_scores.items()
                        if math.isfinite(float(score))
                    ],
                    key=lambda pair: (-pair[1], pair[0]),
                )
            )
            regulatory_blocked = set()
            if regulatory_guard is not None:
                candidates = [code for code, _ in ranked if mainboard_code(code)]
                row["regulatory_ranked_mainboard_candidates"] = candidates
                row["regulatory_checks"] = regulatory_guard.candidates(candidates, session)
                regulatory_blocked = {
                    r["instrument"] for r in row["regulatory_checks"] if r["blocked"]
                }
            eligible: list[str] = []
            labels: dict[str, tuple[str, ...]] = {}
            for code, _ in ranked:
                # A warning prevents new exposure. It does not create an exit or
                # remove an existing holding's RAW FIFO, age or occupied slot.
                if code in regulatory_blocked and code not in held:
                    row["exclusions"].append(
                        {"instrument": code, "reason": "REGULATORY_RISK_NEW_BUY"}
                    )
                    continue
                if (
                    getattr(exchange, "settlement_bridge", None) is not None
                    and code in exchange.settlement_bridge.converted_names
                ):
                    row["exclusions"].append(
                        {"instrument": code, "reason": "FINAL_CASH_CANCELLED_SECURITY"}
                    )
                    continue
                if not mainboard_eligible(
                    code, signal_session, eligibility.get((signal_session, code))
                ):
                    row["exclusions"].append(
                        {"instrument": code, "reason": "MAINBOARD_ASOF_PERMISSION"}
                    )
                    continue
                try:
                    labels[code] = _theme_labels(
                        themes.get((signal_session, code)), signal_session, theme_budget_mode
                    )
                except ValueError:
                    row["exclusions"].append({"instrument": code, "reason": "THEME_ASOF_UNKNOWN"})
                    continue
                eligible.append(code)
            desired = set(eligible[: contract.topk]) if regular_rebalance else held
            row["score_selected_before_affordability"] = (
                sorted(desired) if regular_rebalance else []
            )
            prior_marks: dict[str, tuple[float, float]] = {}
            planning_marks, planning_stale = (
                ({}, [])
                if valuation is None
                else valuation.planning_marks(current, prior.normalize(), held | desired)
            )
            stale_codes = {item["instrument"] for item in planning_stale}
            if planning_stale:
                row["confirmed_halt_planning_marks"] = planning_stale
            for code in held | (desired if exchange.risk_state.accepts_new_risk else set()):
                mark, factor = (
                    float(quotes.loc[(code, prior.normalize()), field])
                    for field in ("$close", "$factor")
                )
                if action_evidence is not None and code in held:
                    # An ex-date reference adjustment is an explicit action
                    # calculation, not an observed quote or new buying power.
                    mark = float(current.get_stock_price(code))
                if code in stale_codes:
                    mark = float(planning_marks[code])
                    if not math.isfinite(factor) or factor <= 0:
                        factor = exchange.ledger.factors[code]
                require(
                    math.isfinite(mark) and mark > 0 and math.isfinite(factor) and factor > 0,
                    "PRIOR_DECISION_MARK_REQUIRED",
                )
                prior_marks[code] = (mark, factor)
            orders = []
            exit_names = held if risk_exit else (held - desired) | set(expired)
            for code in sorted(exit_names):
                age = (
                    1
                    if risk_exit
                    else (
                        contract.normal_max_holding_sessions
                        if code in expired
                        else contract.normal_min_holding_sessions
                    )
                )
                amount = exchange.ledger.sellable(code, session, age)
                if not amount:
                    continue
                factor = prior_marks[code][1]
                order = personal_order(
                    order_id=f"{session}:SELL:{code}",
                    code=code,
                    raw_shares=amount,
                    prior_factor=factor,
                    direction=0,
                    start=start,
                    end=end,
                    cash_budget=0.0,
                    max_raw_buy_price=0.0,
                )
                order.personal_minimum_age = age
                order.personal_exit_reason = (
                    "RISK"
                    if risk_exit
                    else ("NORMAL_MAX_HOLDING_AGE" if age == 20 else "RANK_REPLACEMENT")
                )
                orders.append(order)
            if not regular_rebalance or (
                not policy.market_filter and not exchange.risk_state.accepts_new_risk
            ):
                row["orders"] = [order.personal_id for order in orders]
                return TradeDecisionWO(orders, self)
            held_values = {
                code: float(current.get_stock_amount(code)) * prior_marks[code][0] for code in held
            }
            bonus_values = dict(getattr(current, "bonus_receivable_values", lambda: {})())
            dividend_receivable = float(getattr(current, "dividend_receivable_cny", 0))
            settlement_receivable = float(getattr(current, "settlement_receivable_cny", 0))
            total_equity_values = {
                code: held_values.get(code, 0) + bonus_values.get(code, 0)
                for code in set(held_values) | set(bonus_values)
            }
            cash = float(current.get_cash())
            nav = (
                cash
                + math.fsum(total_equity_values.values())
                + dividend_receivable
                + settlement_receivable
            )
            target_exposure = Decimal(policy.target_entry_exposure)
            if policy.market_filter:
                target_exposure = market_target(market_closes, signal_session)
            row["target_entry_exposure"] = str(target_exposure)
            gross_room = max(
                float(target_exposure) * nav - math.fsum(total_equity_values.values()), 0.0
            )
            slot_budget = float(target_exposure) * nav / policy.slots
            if (
                policy.market_filter
                and target_exposure == Decimal("0.25")
                and math.fsum(total_equity_values.values()) > nav * float(target_exposure)
            ):
                for code in sorted(held & desired - set(expired)):
                    raw_held = exchange.ledger.quantity(code)
                    mark, factor = prior_marks[code]
                    keep_raw = max(0, math.floor(slot_budget / (mark / factor) / 100) * 100)
                    excess = min(
                        raw_held - min(keep_raw, raw_held),
                        exchange.ledger.sellable(
                            code, session, contract.normal_min_holding_sessions
                        ),
                    )
                    if excess <= 0:
                        continue
                    order = personal_order(
                        order_id=f"{session}:SELL:{code}",
                        code=code,
                        raw_shares=excess,
                        prior_factor=factor,
                        direction=0,
                        start=start,
                        end=end,
                        cash_budget=0.0,
                        max_raw_buy_price=0.0,
                    )
                    order.personal_minimum_age = contract.normal_min_holding_sessions
                    order.personal_exit_reason = "MARKET_MA60_TARGET_REDUCTION"
                    orders.append(order)
            # A scheduled MA60 reduction remains executable during a stop-new.
            # The investment stop still prevents all subsequent buy planning.
            if not exchange.risk_state.accepts_new_risk:
                row["orders"] = [order.personal_id for order in orders]
                return TradeDecisionWO(orders, self)
            theme_values: dict[str, float] = {}
            for code, value in total_equity_values.items():
                labels[code] = _theme_labels(
                    themes.get((signal_session, code)), signal_session, theme_budget_mode
                )
                for label in labels[code]:
                    theme_values[label] = theme_values.get(label, 0.0) + value
            exchange.configure_buy_limits(
                prior_nav=nav,
                prior_held_values=held_values,
                theme_labels=labels,
                bonus_receivable_values=bonus_values,
                dividend_receivable_cny=dividend_receivable,
                settlement_receivable_cny=settlement_receivable,
            )
            # Planned sells release neither cash, exposure nor names. A successful
            # sell can create a slot for a later decision; a failed sell never does.
            for code in eligible[: contract.topk]:
                if (
                    code in regulatory_blocked
                    or code in held
                    or code in bonus_values
                    or code in expired
                ):
                    continue
                order_id = f"{session}:BUY:{code}"
                if not exchange.reserve_buy(order_id, code):
                    row["exclusions"].append(
                        {"instrument": code, "reason": "HELD_OR_RESERVED_NAME_LIMIT"}
                    )
                    continue
                mark, factor = prior_marks[code]
                theme_room = min(
                    max(
                        float(Decimal(contract.risk.correlated_theme_cap)) * nav
                        - theme_values.get(label, 0.0),
                        0.0,
                    )
                    for label in labels[code]
                )
                budget = min(
                    cash,
                    gross_room,
                    slot_budget,
                    float(Decimal(contract.risk.single_stock_cap)) * nav,
                    theme_room,
                )
                planning_price = mark * (1 + policy.slippage_bps_per_side / 10000)
                raw_limit = max(0, math.floor(budget / (planning_price / factor)))
                raw = affordable_raw_shares(
                    raw_limit=raw_limit,
                    factor=factor,
                    normalized_price=planning_price,
                    cash_limit=budget,
                    fees=contract.fees,
                    session=session,
                )
                if not raw:
                    exchange.cancel_buy(order_id)
                    row["exclusions"].append(
                        {"instrument": code, "reason": "PRIOR_RAW_LOT_AND_FEES_UNAFFORDABLE"}
                    )
                    continue
                if new_buy_research_check is not None:
                    check = new_buy_research_check(code, signal_session, session)
                    require(
                        type(check) is dict and type(check.get("blocked")) is bool,
                        "P3_RESEARCH_NEW_BUY_CHECK_RESULT",
                    )
                    row.setdefault("research_new_buy_checks", []).append(
                        {"instrument": code, "planned_raw_shares": raw, "check": check}
                    )
                    if check["blocked"]:
                        exchange.cancel_buy(order_id)
                        row["exclusions"].append(
                            {"instrument": code, "reason": "RESEARCH_NEW_BUY_FILTER"}
                        )
                        continue
                planned_notional = (
                    exchange.raw_price_view.notional(code, prior, raw, field="$close")
                    if exchange.raw_price_view is not None
                    else Decimal(str(raw / factor * mark))
                )
                planned_notional *= Decimal(1) + Decimal(policy.slippage_bps_per_side) / Decimal(
                    10000
                )
                planned_value = float(planned_notional)
                planned_fee = float(contract.fees.calculate(planned_notional, 1, session)["total"])
                orders.append(
                    personal_order(
                        order_id=order_id,
                        code=code,
                        raw_shares=raw,
                        prior_factor=factor,
                        direction=1,
                        start=start,
                        end=end,
                        cash_budget=budget,
                        max_raw_buy_price=mark
                        / factor
                        * (1 + float(Decimal(contract.max_buy_gap_fraction))),
                    )
                )
                cash -= planned_value + planned_fee
                gross_room -= planned_value
                for label in labels[code]:
                    theme_values[label] = theme_values.get(label, 0.0) + planned_value
            row.update(
                prior_nav=nav,
                prior_cash=float(current.get_cash()),
                orders=[order.personal_id for order in orders],
            )
            return TradeDecisionWO(orders, self)

    return PersonalFiveStockStrategy(
        signal=scores, risk_degree=float(Decimal(contract.risk.gross_equity_cap))
    )


def run_p3_portfolio(
    *,
    policy: P3Policy,
    market_closes: Any = None,
    mark_only_sessions: frozenset[str] = frozenset(),
    new_buy_research_check: Callable[[str, str, str], dict[str, Any]] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """One continuous native account, including across December/January."""
    from qtrade.research.personal_p3_execution import (
        P3HoldingAudit,
        P3RiskState,
        adapt_source_controls,
        build_p3_exchange_class,
    )

    require(
        type(policy) is P3Policy and type(kwargs["contract"]) is P3Contract,
        "P3_POLICY_AND_CONTRACT_REQUIRED",
    )
    contract = kwargs["contract"]
    require(
        contract.topk == policy.slots
        and contract.rebalance_sessions == policy.review_interval_sessions,
        "P3_POLICY_BINDING",
    )
    require(
        type(mark_only_sessions) is frozenset
        and mark_only_sessions <= set(kwargs["execution_sessions"]),
        "P3_MARK_ONLY_SESSIONS",
    )
    adapt_source_controls(kwargs.get("source_controls"))
    original = original_portfolio.run_personal_portfolio
    local_globals = dict(original.__globals__)
    local_globals["build_strategy"] = partial(
        build_strategy,
        policy=policy,
        review_anchor_session=kwargs["execution_sessions"][0],
        market_closes=market_closes,
        mark_only_sessions=mark_only_sessions,
        new_buy_research_check=new_buy_research_check,
    )
    local_globals["build_exchange_class"] = partial(build_p3_exchange_class, policy=policy)
    local_globals["RiskState"] = P3RiskState
    local_globals["HoldingAudit"] = P3HoldingAudit
    runner = FunctionType(
        original.__code__,
        local_globals,
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    runner.__kwdefaults__ = original.__kwdefaults__
    return runner(**kwargs)
