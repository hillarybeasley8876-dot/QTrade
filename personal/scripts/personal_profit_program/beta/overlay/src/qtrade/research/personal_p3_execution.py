"""P3 execution, continuous-account reporting and accepted-input loading.

Reuse audit: Qlib Exchange owns tradability, volume, Account and Position updates.
The retained personal exchange owns cash envelopes, FIFO and fees. The narrow
subclass below adds adverse execution-price slippage, leaving source RAW quotes
and their native directional masks intact. Fees use slipped turnover, rounded
per existing component HALF_UP fen. Slipped prices retain decimal precision.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
from collections.abc import Callable
from dataclasses import fields
from decimal import Decimal
from pathlib import Path
from types import MethodType
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.account_scope import flat_account_view
from qtrade.research.personal.contract import PersonalContract, digest
from qtrade.research.personal.corporate_actions import ActionEvidence
from qtrade.research.personal.exchange import build_exchange_class
from qtrade.research.personal.fees import FeeBand, FeeSchedule, require
from qtrade.research.personal.holdings import HoldingAudit, HoldingPolicy
from qtrade.research.personal.market_task import _record
from qtrade.research.personal.regulatory_risk import RegulatoryEvidence
from qtrade.research.personal.risk import RiskPolicy, RiskState
from qtrade.research.personal.source_controls import SourceControlAudit, SourceControlRejected
from qtrade.research.personal.study import economic_contract
from qtrade.research.personal_native_comparison import FILES, _pin, _segment
from qtrade.research.personal_p2_context import reuse_source_context
from qtrade.research.personal_p3_strategy import P3Policy, p3_contract, run_p3_portfolio
from qtrade.research.qlib_core.contract import read_json, write_once


class P3SourceControlAudit(SourceControlAudit):
    """Keep an unsupported flat-name fill local to that proposed order."""

    def __init__(self, source: Any, execution_sessions: list[str]) -> None:
        super().__init__(source, execution_sessions)
        self.blocked_new_risk_checks: list[dict[str, Any]] = []
        self._local_buy_check: dict[str, Any] | None = None

    def _reject(self, reason: str, code: str, day: str, **details: Any) -> None:
        if self._local_buy_check is None or details.get("phase") != "BEFORE_NEW_RISK_FILL":
            super()._reject(reason, code, day, **details)
        context = dict(
            reason=reason,
            instrument=code,
            session=day,
            accepted_nav=None,
            **details,
            **self._local_buy_check,
        )
        self.blocked_new_risk_checks.append(context)
        raise SourceControlRejected(context)

    def before_buy(
        self,
        day: str,
        code: str,
        order_id: str,
        raw_shares: int,
        *,
        reject_order_only: bool = False,
    ) -> bool | None:
        require(type(reject_order_only) is bool, "P3_SOURCE_REJECT_ORDER_ONLY")
        require(self._local_buy_check is None, "P3_SOURCE_BUY_CHECK_REENTRY")
        if reject_order_only:
            self._local_buy_check = dict(order_id=order_id, raw_shares=raw_shares)
        try:
            super().before_buy(day, code, order_id, raw_shares)
        except SourceControlRejected as error:
            if (
                not self.blocked_new_risk_checks
                or self.blocked_new_risk_checks[-1] is not error.context
            ):
                raise
            return False
        finally:
            self._local_buy_check = None
        return True if reject_order_only else None

    def report(self) -> dict[str, Any]:
        inherited = super().report()
        body = {key: value for key, value in inherited.items() if key != "source_control_audit_id"}
        body.update(
            blocked_new_risk_checks=self.blocked_new_risk_checks,
            p3_source_audit_adapter=dict(
                policy="FLAT_NEW_NAME_UNSUPPORTED_SOURCE_REJECT_ORDER_V1",
                source_sha256=file_hash(Path(__file__)),
            ),
        )
        return {**body, "source_control_audit_id": digest(body)}


def adapt_source_controls(source: Any) -> None:
    """Preserve the accepted source binding and give each P3 account a fresh audit."""
    if source is None or getattr(source, "_p3_source_audit_adapted", False):
        return
    original_bind = source.bind

    def bind(
        self: Any,
        calendar: list[str],
        instruments: list[str],
        quotes: Any,
        eligibility: dict,
        execution_sessions: list[str],
    ) -> P3SourceControlAudit:
        audit = original_bind(calendar, instruments, quotes, eligibility, execution_sessions)
        require(
            type(audit) is SourceControlAudit and not audit.sessions and not audit.rejections,
            "P3_FRESH_SOURCE_AUDIT_REQUIRED",
        )
        return P3SourceControlAudit(audit.source, audit.execution_sessions)

    source.bind = MethodType(bind, source)
    source._p3_source_audit_adapted = True


class P3RiskState(RiskState):
    """Investment stops persist while a separately recorded data pause can clear."""

    def __init__(self, policy: RiskPolicy, initial_cash: str) -> None:
        super().__init__(policy, initial_cash)
        self.data_pause = False
        self.data_pause_reason: str | None = None
        self.data_reconciled_session: str | None = None
        self.exchange: Any = None

    @property
    def accepts_new_risk(self) -> bool:
        return super().accepts_new_risk and not self.data_pause

    def pause_data(self, reason: str) -> None:
        self.data_pause = True
        self.data_pause_reason = reason

    def observe(self, session: str, nav: str) -> dict[str, Any]:
        row = super().observe(session, nav)
        row.update(
            data_pause=self.data_pause,
            data_pause_reason=self.data_pause_reason,
            data_reconciled_session=self.data_reconciled_session,
        )
        return row


class P3HoldingAudit(HoldingAudit):
    """Retain source/valuation limits and distinguish their pause from losses."""

    def mark(self, position: Any, day: Any) -> None:
        investment_stop = self.risk_state.stop_new
        investment_reason = self.risk_state.reason
        # A failed provenance or stale-limit check keeps the inherited rejection
        # and halt. Only a successful bounded mark reaches the adaptation below.
        super().mark(position, day)
        self.risk_state.stop_new = investment_stop
        self.risk_state.reason = investment_reason
        stale = self.inner.days[-1]["stale_holdings"]
        if stale:
            self.risk_state.pause_data("CONFIRMED_HELD_HALT_BOUNDED_STALE_MARK")
            return
        exchange = self.risk_state.exchange
        require(exchange is not None, "P3_DATA_RECONCILIATION_EXCHANGE")
        exchange.assert_native_position(position, str(day.date()))
        self.risk_state.data_pause = False
        self.risk_state.data_pause_reason = None
        self.risk_state.data_reconciled_session = str(day.date())

    def summary(self) -> dict[str, Any]:
        return {
            **super().summary(),
            "data_pause_policy": "P3_CONFIRMED_HALT_FRESH_SOURCE_AND_ACCOUNT_RECONCILIATION_V1",
            "data_pause": self.risk_state.data_pause,
            "data_reconciled_session": self.risk_state.data_reconciled_session,
            "investment_stop_recovery": "EXPLICIT_HUMAN_AND_RECONCILIATION",
        }


def build_p3_exchange_class(contract: Any, *, policy: P3Policy) -> type:
    Base = build_exchange_class(contract)
    slip = Decimal(policy.slippage_bps_per_side) / Decimal(10000)

    class P3Exchange(Base):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.risk_state.exchange = self

        def _calc_trade_info_by_order(
            self, order: Any, position: Any, dealt_order_amount: dict
        ) -> tuple[float, float, float]:
            require(
                position is not None and str(order.start_time.date()) == self.session,
                "SESSION_CASH_SNAPSHOT_REQUIRED",
            )
            if (
                order.direction == 1
                and self.regulatory_guard is not None
                and self.regulatory_guard.check(order.stock_id, self.session, "NATIVE_FILL")[
                    "blocked"
                ]
            ):
                return self._zero(order, "REGULATORY_RISK_NEW_BUY", math.nan)
            native = float(
                self.get_deal_price(
                    order.stock_id, order.start_time, order.end_time, order.direction
                )
            )
            actual_open = float(
                self.get_quote_info(order.stock_id, order.start_time, order.end_time, "$open")
            )
            require(
                math.isfinite(actual_open) and actual_open > 0 and native == actual_open,
                "OPEN_UNAVAILABLE_NO_CLOSE_FALLBACK",
            )
            factor = float(self.get_factor(order.stock_id, order.start_time, order.end_time))
            reference = native
            if self.raw_price_view is not None:
                require(factor == 1.0, "SOURCE_RAW_PRICE_RAW_FACTOR_ONE")
                reference = self.raw_price_view.restore(
                    order.stock_id, order.start_time, order.end_time, "$open", native
                )
            self.ledger.check_factor(order.stock_id, factor)
            multiplier = Decimal(1) + (slip if order.direction == 1 else -slip)
            price = float(Decimal(str(reference)) * multiplier)
            order.personal_raw_reference_open = reference / factor
            order.factor = factor
            order.amount = order.personal_raw_shares / factor
            order.deal_amount = order.amount
            self._clip_amount_by_volume(order, dealt_order_amount)
            raw_capacity = max(0, math.floor(order.deal_amount * factor))
            raw_limit = min(order.personal_raw_shares, raw_capacity)

            def notional(quantity: int) -> Decimal:
                raw = (
                    self.raw_price_view.notional(order.stock_id, order.start_time, quantity)
                    if self.raw_price_view is not None
                    else Decimal(str(quantity / factor * reference))
                )
                return raw * multiplier

            if order.direction == 1:
                if not self.risk_state.accepts_new_risk:
                    return self._zero(order, "HALTED_OR_STOP_NEW", price)
                if reference / factor > order.personal_max_raw_buy_price:
                    return self._zero(order, "EXECUTION_GAP_ABOVE_PREDECLARED_PRICE", price)
                remaining = max(self.opening_cash - self.buy_cash_used, Decimal(0))
                cash = min(
                    float(position.get_cash()),
                    float(remaining),
                    order.personal_cash_budget,
                    self._actual_buy_risk_room(order.stock_id),
                )
                low, high = 0, raw_limit // 100
                while low < high:
                    middle = (low + high + 1) // 2
                    value = notional(middle * 100)
                    fee = contract.fees.calculate(value, 1, self.session)["total"]
                    fits = (
                        value + fee <= Decimal(str(cash))
                        and cash - (float(value) + float(fee)) >= 0
                    )
                    if fits:
                        low = middle
                    else:
                        high = middle - 1
                raw_fill = low * 100
            else:
                held = self.ledger.quantity(order.stock_id)
                raw_fill = min(
                    raw_limit,
                    self.ledger.sellable(
                        order.stock_id, self.session, getattr(order, "personal_minimum_age", 1)
                    ),
                )
                if raw_fill != held:
                    raw_fill = raw_fill // 100 * 100
            if raw_fill == 0:
                return self._zero(order, "CASH_LOT_CAPACITY_OR_T_PLUS_ONE", price)
            order.deal_amount = raw_fill / factor
            value = float(notional(raw_fill))
            fee = float(
                contract.fees.calculate(str(value), int(order.direction), self.session)["total"]
            )
            if order.direction == 0 and float(position.get_cash()) + value - fee < 0:
                return self._zero(order, "SELL_FEE_EXCEEDS_CASH_AND_PROCEEDS", price)
            require(order.deal_amount <= raw_capacity / factor, "NATIVE_CAPACITY_OVERRUN")
            if order.direction == 1 and getattr(self, "source_audit", None) is not None:
                held_names, pending_names = self.source_audit._names(
                    position, getattr(self, "action_bridge", None), self.session
                )
                local_rejection = (
                    self.ledger.quantity(order.stock_id) == 0
                    and order.stock_id not in held_names | pending_names
                )
                accepted = self.source_audit.before_buy(
                    self.session,
                    order.stock_id,
                    order.personal_id,
                    raw_fill,
                    reject_order_only=local_rejection,
                )
                if accepted is False:
                    reason = self.source_audit.blocked_new_risk_checks[-1]["reason"]
                    return self._zero(order, reason, price)
            return price, value, fee

        def deal_order(self, order: Any, **kwargs: Any) -> tuple[float, float, float]:
            result = super().deal_order(order, **kwargs)
            event = self.events[-1]
            reference = getattr(order, "personal_raw_reference_open", None)
            event.update(
                raw_reference_open=reference,
                slippage_bps_per_side=policy.slippage_bps_per_side,
                slippage_cost_cny=0.0
                if not event["raw_shares"]
                else abs(event["trade_value"] - reference * event["raw_shares"]),
                execution_price_basis="RAW_OPEN_ADVERSE_RESEARCH_SLIPPAGE",
            )
            return result

    return P3Exchange


def contract_from_descriptor(value: dict[str, Any]) -> PersonalContract:
    """Read retained contract documents without weakening the original class."""
    raw = {field.name: value[field.name] for field in fields(PersonalContract)}
    raw["purpose"] = "SOFTWARE_VALIDATION_ONLY"
    raw["fees"] = FeeSchedule(
        **{**raw["fees"], "bands": tuple(FeeBand(**band) for band in raw["fees"]["bands"])}
    )
    raw["risk"] = RiskPolicy(**raw["risk"])
    return PersonalContract(**raw)


def load_native_request(request: dict[str, Any]) -> dict[str, Any]:
    """Consume one accepted preparation with only used-input pin checks.

    Scores can be a new P3 model's frozen predictions. The accepted source
    context supplies quotes and permissions, independent of model identity.
    """
    import pandas as pd

    preparation = Path(request["preparation_root"])
    manifest = read_json(preparation / "market-preparation.json")
    require(
        file_hash(preparation / "market-preparation.json") == request["preparation_sha256"],
        "P3_PREPARATION_PIN",
    )
    raw = Path(request["readiness_path"]).read_bytes()
    basis = gzip.decompress(raw) if str(request["readiness_path"]).endswith(".gz") else raw
    from hashlib import sha256

    require(sha256(basis).hexdigest() == request["readiness_sha256"], "P3_READINESS_PIN")
    cache_max_symbols = request.get("source_cache_max_symbols", 128)
    require(
        type(cache_max_symbols) is int
        and cache_max_symbols > 0
        and (
            "source_cache_max_symbols" not in request
            or cache_max_symbols <= len(manifest["mainboard_instruments"])
        ),
        "P3_SOURCE_CACHE_MAX_SYMBOLS",
    )
    source, receipt = reuse_source_context(
        manifest,
        json.loads(basis),
        reuse_preparation_binding=True,
        cache_max_symbols=cache_max_symbols,
        allow_truncated_action_reader=True,
    )
    adapt_source_controls(source)
    sessions = list(request["execution_sessions"])
    require(sessions and sessions == sorted(set(sessions)), "P3_EXECUTION_SESSIONS")
    actions = request.get("corporate_actions")
    actions = (
        None
        if actions is None
        else ActionEvidence(Path(actions["root"]), actions["sha256"], source.calendar)
    )
    holding = (
        None
        if request.get("holding_policy") is None
        else HoldingPolicy(**request["holding_policy"])
    )
    regulatory = request.get("regulatory_risk")
    regulatory = (
        None
        if regulatory is None
        else RegulatoryEvidence(Path(regulatory["root"]), regulatory["sha256"])
    )
    scoped_actions = flat_account_view(actions, source.calendar, sessions)
    receipt["used_preparation_files"] = {}
    receipt["provider_quote_binding_required"] = (
        "NATIVE_ALL_CONSUMED_FIELDS_EXACT_QUOTE_VALUE_ORACLE"
    )

    def pinned_preparation(name: str) -> Path:
        path = preparation / name
        expected = manifest["files"][name]
        require(
            path.stat().st_size == expected["bytes"] and file_hash(path) == expected["sha256"],
            "P3_USED_PREPARATION_PIN",
        )
        receipt["used_preparation_files"][name] = dict(expected)
        return path

    for name in manifest["files"]:
        if name.startswith(("raw-provider/calendars/", "raw-provider/instruments/")):
            pinned_preparation(name)
    prediction = Path(request["prediction_path"])
    require(file_hash(prediction) == request["prediction_sha256"], "P3_PREDICTION_PIN")
    scores = pd.read_parquet(prediction)["score"]
    quote_days = source.calendar[
        source.calendar.index(sessions[0]) - 1 : source.calendar.index(sessions[-1]) + 1
    ]
    quotes = pd.concat(
        {
            code: pd.read_parquet(pinned_preparation(f"raw-quotes/{code}.parquet"))
            for code in source.instruments
        },
        names=["instrument"],
    ).sort_index()
    eligibility = {}
    for code in source.instruments:
        rows = source.read_symbol(code)
        eligibility.update(
            {(day, code): source.eligibility_at(rows, code, day) for day in quote_days}
        )
    return dict(
        provider_root=preparation / "raw-provider",
        calendar=source.calendar,
        execution_sessions=sessions,
        instruments=source.instruments,
        quotes=quotes,
        scores=scores,
        eligibility=eligibility,
        themes={},
        contract=economic_contract(manifest["proposal"]["economics"]),
        theme_budget_mode="C0_UNKNOWN_ALL_NAMES_CORRELATED",
        action_evidence=scoped_actions,
        holding_policy=holding,
        source_controls=source,
        regulatory_evidence=regulatory,
        _source_reuse_receipt=receipt,
    )


def checkpoint(output: Path) -> dict[str, Any]:
    """A replay checkpoint retains enough evidence to verify restored accounts."""
    positions = read_json(output / "positions.json")["positions"]
    risks = read_json(output / "risk.json")["observations"]
    fifo = read_json(output / "fifo.json")
    orders = read_json(output / "execution-orders.json")["orders"]
    require(bool(positions) and len(positions) == len(risks), "P3_CHECKPOINT_CLOSES")
    state = dict(
        schema_version="qtrade.personal-p3-replay-checkpoint.v1",
        last_processed_session=positions[-1]["session"],
        completed_sessions=[row["session"] for row in positions],
        position=positions[-1],
        risk=risks[-1],
        fifo=fifo,
        order_count=len(orders),
        order_ledger_sha256=digest(orders),
        restore_mode="CONTINUOUS_ACCOUNT_REPLAY_WITH_IMMUTABLE_PREFIX_VERIFICATION",
        native_artifact_pins={
            name: file_hash(output / name)
            for name in (
                "positions.json",
                "execution-orders.json",
                "risk.json",
                "fifo.json",
                "decisions.json",
            )
        },
        live_trading_enabled=False,
        broker_orders_enabled=False,
    )
    return {**state, "checkpoint_id": digest(state)}


def verify_replay_prefix(previous: Path, replay: Path) -> dict[str, Any]:
    """Reject changed earlier orders, cash, holdings, FIFO ages or risk history."""
    prior = checkpoint(previous)
    cutoff = prior["last_processed_session"]
    for filename, key in (
        ("positions.json", "positions"),
        ("risk.json", "observations"),
        ("execution-orders.json", "orders"),
        ("decisions.json", "decisions"),
    ):
        old = read_json(previous / filename)[key]
        new = [row for row in read_json(replay / filename)[key] if row["session"] <= cutoff]
        require(old == new, "P3_REPLAY_PREFIX_CHANGED_" + key.upper())
    old_fifo = read_json(previous / "fifo.json")
    new_fifo = read_json(replay / "fifo.json")
    require(
        old_fifo["closed"] == [row for row in new_fifo["closed"] if row["exit_session"] <= cutoff]
        and old_fifo.get("action_credits", [])
        == [row for row in new_fifo.get("action_credits", []) if row["credit_session"] <= cutoff],
        "P3_REPLAY_FIFO_PREFIX_CHANGED",
    )
    return dict(
        verified=True, through_session=cutoff, previous_checkpoint_id=prior["checkpoint_id"]
    )


def path_metrics(output: Path, checked: dict[str, Any]) -> dict[str, Any]:
    """Economic summaries share the independently reconciled native daily rows."""
    rows = checked["rows"]
    monthly, quarterly = {}, {}
    previous = Decimal("30000")
    for row in rows:
        nav = Decimal(row["nav_cny"])
        month = row["session"][:7]
        quarter = row["session"][:4] + "-Q" + str((int(row["session"][5:7]) - 1) // 3 + 1)
        for groups, key in ((monthly, month), (quarterly, quarter)):
            if key not in groups:
                groups[key] = {"opening_nav_cny": str(previous)}
            groups[key].update(
                closing_nav_cny=str(nav),
                return_fraction=str(nav / Decimal(groups[key]["opening_nav_cny"]) - 1),
            )
        previous = nav
    fifo = read_json(output / "fifo.json")
    closed = fifo["closed"]
    shares = sum(lot["raw_shares"] for lot in closed)
    orders = read_json(output / "execution-orders.json")["orders"]
    return dict(
        net_profit_cny=str(previous - Decimal("30000")),
        mean_stock_exposure=str(
            sum(
                (Decimal(row["stock_exposure_fraction"]) for row in rows),
                Decimal(0),
            )
            / len(rows)
        ),
        risk_stop_new_sessions=sum(row["stop_new"] for row in rows),
        risk_halted_sessions=sum(row["halted"] for row in rows),
        slippage_cost_cny=str(
            sum((Decimal(str(row["slippage_cost_cny"])) for row in orders), Decimal(0))
        ),
        closed_fifo_batches=len(closed),
        right_censored_fifo_batches=len(fifo["right_censored"]),
        share_weighted_closed_holding_sessions=None
        if not shares
        else sum(lot["sessions"] * lot["raw_shares"] for lot in closed) / shares,
        monthly_returns=monthly,
        quarterly_returns=quarterly,
        worst_quarter_return=min(
            (group["return_fraction"] for group in quarterly.values()), key=Decimal
        ),
    )


def run_portfolios(
    request: dict[str, Any], output: Path, *,
    new_buy_research_check: Callable[[str, str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run explicitly selected model-policy paths through one common contract."""
    require(not output.exists(), "P3_FRESH_OUTPUT")
    require(
        (new_buy_research_check is not None) == ("research_new_buy_filter" in request)
        and (new_buy_research_check is None or callable(new_buy_research_check)),
        "P3_RESEARCH_NEW_BUY_FILTER_BINDING",
    )
    arguments = load_native_request(request)
    receipt = arguments.pop("_source_reuse_receipt")
    parent = arguments.pop("contract")
    market_closes = None
    if request.get("market_filter", False):
        import pandas as pd

        market_path = Path(request["market_closes_path"])
        require(file_hash(market_path) == request["market_closes_sha256"], "P3_MARKET_CLOSE_PIN")
        market_closes = pd.read_parquet(market_path)["close"]
    output.mkdir(parents=True)
    write_once(output / "request.json", request)
    results, daily, trades = {}, [], []
    for policy_id in request.get("policy_ids", ["S0"]):
        policy = P3Policy(
            policy_id,
            request.get("extra_slippage_bps_per_side", 0),
            request.get("market_filter", False),
        )
        contract = p3_contract(parent, policy, unknown_bucket_cap=request["unknown_bucket_cap"])
        root = output / policy_id
        component = run_p3_portfolio(
            policy=policy, contract=contract, output=root, market_closes=market_closes,
            new_buy_research_check=new_buy_research_check, **arguments
        )
        require((root / "positions.json").is_file(), "P3_NATIVE_PATH_INCOMPLETE")
        pins = {policy_id + "/" + name: _pin(root / name) for name in FILES}
        checked = _segment(output, policy_id, pins, role="parent")
        snapshots = read_json(root / "positions.json")["positions"]
        for row, snapshot in zip(checked["rows"], snapshots, strict=True):
            stock_value = Decimal(row["market_value_cny"]) + Decimal(
                str(snapshot.get("bonus_receivable_value_cny", 0))
            )
            row["stock_exposure_fraction"] = str(stock_value / Decimal(row["nav_cny"]))
        write_once(root / "checkpoint.json", checkpoint(root))
        summary = checked["summary"]
        summary.update(
            **path_metrics(root, checked),
            policy_id=policy_id,
            model_id=request.get("model_id"),
            budget_exceeded=Decimal(summary["maximum_drawdown"]) >= Decimal("0.10"),
        )
        write_once(root / "p3-summary.json", summary)
        for row in checked["rows"]:
            daily.append(
                dict(
                    policy_id=policy_id,
                    model_id=request.get("model_id"),
                    **{
                        key: value
                        for key, value in row.items()
                        if key not in {"holdings", "pending_share_rights"}
                    },
                )
            )
        for order in read_json(root / "execution-orders.json")["orders"]:
            require(
                contract.fees.calculate(
                    str(order["trade_value"]), order["direction"], order["session"]
                )
                == {key: Decimal(value) for key, value in order["fee_components"].items()},
                "P3_EXACT_EXECUTION_FEES",
            )
            trades.append(
                dict(
                    policy_id=policy_id,
                    model_id=request.get("model_id"),
                    **{
                        key: value
                        for key, value in order.items()
                        if key not in {"fee_components", "regulatory_check"}
                    },
                )
            )
        recorder = _record(
            root,
            [path for path in sorted(root.rglob("*")) if path.is_file()],
            namespace="personal-p3-" + policy_id.lower(),
        )
        results[policy_id] = dict(summary=summary, component=component, recorder=recorder)
    for filename, rows in (
        ("p3_daily.csv", daily),
        ("p3_trades.csv", trades),
        ("p3_metrics.csv", [item["summary"] for item in results.values()]),
    ):
        with (output / filename).open("w", encoding="utf-8-sig", newline="") as handle:
            keys = list(
                dict.fromkeys(key for row in rows for key in row if not isinstance(row[key], dict))
            )
            writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    write_once(output / "source-context-reuse.json", receipt)
    result = dict(
        schema_version="qtrade.personal-p3-portfolios.v1",
        state="COMPLETED",
        model_id=request.get("model_id"),
        prediction_sha256=request["prediction_sha256"],
        policies=results,
        continuous_account=True,
        engine_account_initializations_per_path=1,
        unknown_theme_policy="UNKNOWN_BUCKET_CAP_EQUALS_GROSS_50PCT"
        if request["unknown_bucket_cap"] == "0.50"
        else "RETAINED_C0_UNKNOWN_BUCKET_30PCT",
        historical_pit_certified=False,
        broker_fee_verified=False,
        live_trading_enabled=False,
        broker_orders_enabled=False,
    )
    if new_buy_research_check is not None:
        result["research_new_buy_filter"] = request["research_new_buy_filter"]
    result["result_id"] = digest(result)
    write_once(output / "acceptance.json", result)
    return result
