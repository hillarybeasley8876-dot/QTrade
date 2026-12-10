"""Independent Qlib 0.9.7 ETF accounting under QTrade risk and OMS."""

import argparse
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal as D
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from etf_replay import BASELINES, CAPITAL, FEE, TICK, Book, Market, execute, money, score_matrix, signals
from qlib.backtest.decision import Order as NativeOrder
from qlib.backtest.exchange import Exchange
from qlib.backtest.position import Position as NativePosition
from qtrade.audit.log import AuditLog
from qtrade.domain.models import AccountSnapshot, Instrument, OrderRequest, OrderStatus, Position, Side
from qtrade.oms.manager import OrderManager
from qtrade.research.personal.exchange import FifoLedger
from qtrade.risk import RiskContext, RiskEngine, RiskLimits


SHANGHAI = ZoneInfo("Asia/Shanghai")


class EtfExchange(Exchange):
    """Bridge accepted 100-unit fills to Qlib's native position update."""

    def __init__(self):
        pass

    def check_order(self, order):
        return order.amount > 0 and order.amount % 100 == 0

    def _calc_trade_info_by_order(self, order, position, dealt_order_amount):
        day = order.start_time.date().isoformat()
        price = order.raw_execution_price
        trade_value = price * int(order.amount)
        fee = FEE.calculate(trade_value, int(order.direction), day)["total"]
        order.deal_amount = order.amount
        order.factor = 1.
        return float(price), float(trade_value), float(fee)


class NativeBook(Book):
    def __init__(self, market):
        super().__init__(market)
        self.position = NativePosition(float(CAPITAL), position_dict={})
        self.fifo = FifoLedger(list(market.days))
        self.native = EtfExchange()
        audit = AuditLog()
        self.oms = OrderManager(audit)
        self.risk = RiskEngine(RiskLimits(D(100_000), 3_000_000, D(100_000),
                                          estimated_buy_fee_rate=D(".0005"),
                                          minimum_buy_fee=D(5)), audit)

    def settle_rights(self, day):
        before = self.cash
        super().settle_rights(day)
        self.position.position["cash"] += float(self.cash - before)
        if abs(self.position.get_cash() - float(self.cash)) > .00001:
            raise ValueError(f"Entitlement cash mismatch on {day}")

    def fill(self, day, symbol, quantity, price, side, signal):
        stamp = datetime.combine(date.fromisoformat(day), time(9, 30), SHANGHAI)
        sid = f"{day}:{symbol}:{side}"
        settlement = stamp.date() + timedelta(days=1) if side == 1 else None
        instrument = Instrument(symbol, "SSE" if symbol.startswith("sh") else "SZSE", "ETF", 100, TICK)
        context = AccountSnapshot(self.cash, {
            s: Position(s, qty, money(self.position.get_stock_price(s))) for s, qty in self.holdings.items()})
        observed = {s: money(self.market.trades[s][day]["open"]) for s in (self.holdings.keys() | {symbol})}
        request = OrderRequest(sid, "etf-research", "isolated", symbol, Side.BUY if side == 1 else Side.SELL,
                               price, quantity, stamp, stamp.date(), settlement)
        order, _ = self.oms.create(request, now=stamp)
        self.oms.transition(order, OrderStatus.RISK_PENDING, now=stamp)
        checked = self.risk.assess(request, RiskContext(
            context, {symbol: instrument}, observed, stamp, True, True, stamp,
            sellable_quantities={symbol: self.fifo.sellable(symbol, day)}))
        if not checked.passed:
            self.oms.transition(order, OrderStatus.RISK_REJECTED, now=stamp, reason=checked.reason)
            self.rejected["NATIVE_RISK:" + checked.reason] += 1
            return
        for status in (OrderStatus.RISK_PASSED, OrderStatus.SUBMITTED, OrderStatus.ACCEPTED):
            self.oms.transition(order, status, now=stamp)
        native = NativeOrder(symbol, quantity, NativeOrder.BUY if side == 1 else NativeOrder.SELL,
                             pd.Timestamp(stamp.date()), pd.Timestamp(stamp.date()))
        native.raw_execution_price = price
        _, fee, _ = self.native.deal_order(native, position=self.position, dealt_order_amount={})
        if native.deal_amount != quantity:
            raise ValueError(f"Inconsistent native fill on {day}")
        self.oms.apply_fill(order, quantity, now=stamp)
        self.fifo.fill(symbol, int(side == 1), quantity, day, 1.)
        super().fill(day, symbol, quantity, price, side, signal)
        self.fills[-1]["native_order_id"] = order.internal_order_id
        self.fills[-1]["native_order_status"] = order.status.value
        expected_fee = self.fills[-1]["fee"]
        if (abs(self.position.get_cash() - float(self.cash)) > .00001 or
                abs(float(expected_fee) - fee) > .00001):
            raise ValueError(f"Native cash or cost mismatch on {day}")

    def record_rights(self, day):
        super().record_rights(day)
        mark = D(0)
        for symbol, qty in self.holdings.items():
            price = money(self.market.marks[symbol][day])
            self.position.update_stock_price(symbol, float(price))
            if abs(self.position.get_stock_amount(symbol) - qty) > .000001 or self.fifo.quantity(symbol) != qty:
                raise ValueError(f"Native lot mismatch on {day}")
            mark += qty * price
        if abs(self.position.calculate_value() - float(self.cash + mark)) > .00001:
            raise ValueError(f"Native mark mismatch on {day}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "calendar", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("first")
    cli.add_argument("last")
    args = cli.parse_args()
    if os.environ.get("LIVE_TRADING_ENABLED") != "false":
        raise ValueError("Explicit PAPER-only environment required")
    market = Market(args.data, args.calendar, args.first, args.last)
    ingredients = signals(market)
    chosen = [rule for rule in BASELINES if rule.name in {"C00", "C02", "C03", "C07"}]
    for code in ("C03", "C07"):
        base = next(rule for rule in chosen if rule.name == code)
        chosen.extend(replace(base, name=f"{code}_NATIVE_SL{bp}", slip_bp=bp, gate=True)
                      for bp in (5, 10, 15))
    scores = {rule.name: score_matrix(ingredients, rule) for rule in chosen}
    rows = execute(market, "native", chosen, scores, args.output, book_class=NativeBook)
    pd.DataFrame(rows).to_csv(args.output / "experiment_summary.csv", index=False)
