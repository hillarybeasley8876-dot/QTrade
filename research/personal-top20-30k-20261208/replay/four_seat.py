"""Four-slot portfolio inputs and execution over the existing QTrade PAPER runtime."""

from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, time
from decimal import Decimal as D, ROUND_CEILING, ROUND_FLOOR
from zoneinfo import ZoneInfo

from qtrade.domain import Instrument, OrderRequest, OrderStatus, RuntimeMode, Side
from qtrade.execution import FeeSchedule
from qtrade.research.forward_paper import ForwardPaperBook, ForwardTarget
from qtrade.risk import RiskContext

P4_FEES = FeeSchedule('p4-current-scenario-v1', D('.0005'), D('.0005'), D('5'),
                     transfer_rate=D('.00001'))
TOP20_FEES = FeeSchedule('top20-8bp-5bp-min5-v1', D('.0008'), D('.0005'), D('5'))
SLIP = D('.0005')
STOP_DRAWDOWN = D('.10')
MAX_CONCENTRATION = D('.30')
SHANGHAI = ZoneInfo('Asia/Shanghai')
LIMITATIONS = (
    'Retrospective historical PAPER replay; historical market as-of timestamps are not certified.',
    'No opening auction queue position or capacity beyond the prior-volume rule is proven.',
    'Historical action uncertainty for a held name stops the account before orders or valuation.',
)


@dataclass(frozen=True)
class FrozenBuy:
    symbol: str
    rank: int
    score: D
    signal_close: D | None
    quantity: D


@dataclass(frozen=True)
class FourSeatTarget(ForwardTarget):
    score_session: date
    review_scheduled: bool
    opening_slots: tuple[str, ...]
    candidates: tuple[FrozenBuy, ...]
    exits: tuple[tuple[str, int | D, int, int], ...]
    target_exposure: D
    stops_new_risk: bool

    def validate(self):
        super().validate()
        if not self.score_session < self.execution_at.date() or self.weights:
            raise ValueError('Invalid four-seat signal clock or target weights')
        if len(self.opening_slots) > 4 or not D('0') < self.target_exposure <= D('.95'):
            raise ValueError('Invalid four-seat count or exposure')
        symbols = [row.symbol for row in self.candidates]
        if (len(symbols) > 20 or len(set(symbols)) != len(symbols)
                or [row.rank for row in self.candidates] != list(range(1, len(symbols) + 1))
                or any(not row.score.is_finite() or row.quantity < 0 for row in self.candidates)):
            raise ValueError('Invalid frozen ranks or buy quantities')


def prior_close_quantity(price, budget, fees, *, fractional=False):
    if price is None or price <= 0 or budget <= fees.minimum_commission:
        return D(0)
    increment = D('.000001') if fractional else D(100)
    planned_price = price * (1 + SLIP)
    low, high = 0, int(budget / planned_price / increment)
    while low < high:
        middle = (low + high + 1) // 2
        quantity = middle * increment
        all_in = quantity * planned_price + fees.calculate(Side.BUY, planned_price, quantity)
        if all_in <= budget:
            low = middle
        else:
            high = middle - 1
    return low * increment


def freeze_review(book, signal, execution, scores, marks, previous, *, review_scheduled, source_pin,
                  target_exposure=D('.80'), fractional=False):
    previous = previous or {}
    generated = datetime.combine(signal, time(18), SHANGHAI)
    nav = D(previous.get('net_asset_value', book.opening_cash))
    holdings = previous.get('holdings', {})
    ages = previous.get('holding_age', {})
    score_rows = scores[:20] if review_scheduled and not previous.get('stops_new_risk') else ()
    candidates = tuple(
        FrozenBuy(symbol, rank, score, marks.get(symbol), prior_close_quantity(
            marks.get(symbol), nav * target_exposure / 4, book.fees, fractional=fractional))
        for rank, (symbol, score) in enumerate(score_rows, 1)
    )
    ranks = {row.symbol: row.rank for row in candidates}
    exits = tuple(sorted(
        ((symbol, D(holdings[symbol]) if fractional else int(holdings[symbol]),
          ranks.get(symbol, 21), ages[symbol])
         for symbol in holdings if ages[symbol] >= 5 and ranks.get(symbol, 21) > 4),
        key=lambda row: (-row[2], -row[3], row[0]),
    )) if candidates else ()
    return FourSeatTarget(
        book.strategy_id, signal.isoformat(), source_pin, 'four-seat-v1', generated, execution,
        {}, LIMITATIONS, signal, review_scheduled, tuple(sorted(holdings)), candidates, exits,
        target_exposure, bool(previous.get('stops_new_risk')),
    )


def held_issue(session, symbols):
    issues = {}
    for symbol in sorted(symbols):
        row = session.securities.get(symbol)
        if row is None or row.raw_close <= 0 or row.raw_open <= 0:
            issues[symbol] = 'HELD_RAW_MARK_MISSING'
        elif row.corporate_action_clear is not True:
            issues[symbol] = 'HELD_ACTION_UNCONFIRMED'
        elif row.block_reason() == 'INVALID_TRADING_CONSTRAINTS':
            issues[symbol] = 'HELD_MARK_CONSTRAINTS_INVALID'
    return issues


def open_fill_price(security, side):
    return security.raw_open * (1 + SLIP if side is Side.BUY else 1 - SLIP)


def check_open(session, symbol, side, quantity):
    security = session.securities.get(symbol)
    if security is None:
        return 'MISSING_MARKET'
    # Risk-warning stocks cannot add exposure. Reductions can proceed only through
    # the published direction-specific band and all native sell checks.
    reason = replace(security, st=False).block_reason() if side is Side.SELL else security.block_reason()
    if reason:
        return reason
    price = open_fill_price(security, side)
    if side is Side.BUY and (security.raw_open >= security.upper_limit or price > security.upper_limit):
        return 'LIMIT_UP_BUY_BLOCKED'
    if side is Side.SELL and (security.raw_open <= security.lower_limit or price < security.lower_limit):
        return 'LIMIT_DOWN_SELL_BLOCKED'
    if quantity > security.previous_session_volume // 100:
        return 'ONE_PERCENT_PREVIOUS_SESSION_VOLUME_LIMIT'
    return None


def outcome(target, market, broker, previous):
    previous = previous or {}
    result = {
        'mode': 'PAPER' if isinstance(broker, NativeOrders) else 'CONTINUOUS_DIAGNOSTIC',
        'session': market.trading_day.isoformat(), 'target_id': target.identity,
        'review_scheduled': target.review_scheduled, 'review_eligible': bool(target.candidates),
        'holdings': broker.holdings(), 'cash': broker.cash(), 'net_asset_value': None,
        'blocked': {}, 'orders': [], 'fills': [], 'replacements': 0,
        'score_session': target.score_session.isoformat(), 'market_evidence': market.market_evidence,
        'LIVE_TRADING_ENABLED': False, 'broker_orders_enabled': False,
    }
    issues = held_issue(market, broker.holdings())
    if issues:
        broker.halt('Held historical market or corporate action requires reconciliation')
        return dict(result, status='HALTED_UNVALUED', blocked=issues)
    if target.score_session != market.previous_session or tuple(sorted(broker.holdings())) != target.opening_slots:
        raise ValueError('Frozen T close holdings or signal are inconsistent with the replay')
    blocked = result['blocked']
    bought_today = set()
    native_rejected_buys = set()

    def buy_reason(row, *, after_sale=None):
        if not row.quantity:
            return 'SIGNAL_CLOSE_UNAVAILABLE' if row.signal_close is None else 'SIGNAL_BUDGET_BELOW_ONE_LOT'
        failure = check_open(market, row.symbol, Side.BUY, row.quantity)
        if failure:
            return failure
        buy = market.securities[row.symbol]
        price = open_fill_price(buy, Side.BUY)
        spent = price * row.quantity
        fee = broker.fees.calculate(Side.BUY, price, row.quantity)
        available = broker.cash()
        gross = sum((market.securities[symbol].raw_open * quantity
                     for symbol, quantity in broker.holdings().items()), D(0))
        if after_sale:
            symbol, quantity = after_sale
            sell = market.securities[symbol]
            sell_price = open_fill_price(sell, Side.SELL)
            available += sell_price * quantity - broker.fees.calculate(Side.SELL, sell_price, quantity)
            gross -= sell.raw_open * quantity
        if spent + fee > available:
            return 'INSUFFICIENT_ACTUAL_CASH_AT_FROZEN_QTY'
        gross_post = gross + buy.raw_open * row.quantity
        equity_post = available - spent - fee + gross_post
        if max(spent, buy.raw_open * row.quantity) > equity_post * MAX_CONCENTRATION:
            return 'SINGLE_NAME_EXPOSURE_ABOVE_30_PCT'
        if gross_post > equity_post * target.target_exposure:
            return 'ENTRY_GROSS_EXPOSURE_ABOVE_TARGET'
        return None

    def execute(symbol, side, quantity, rank):
        order, fill = broker.execute(market, target.identity, symbol, side, quantity, rank)
        result['orders'].append(order)
        if fill is None:
            blocked[symbol] = order['reason'] or order['status']
            if side is Side.BUY:
                native_rejected_buys.add(symbol)
            return False
        result['fills'].append(fill)
        if side is Side.BUY:
            bought_today.add(symbol)
        return True

    def fill_vacancy(rank_limit):
        for row in target.candidates:
            if (row.rank >= rank_limit or row.symbol in broker.holdings() or row.symbol in target.opening_slots
                    or row.symbol in native_rejected_buys):
                continue
            reason = buy_reason(row)
            if reason:
                blocked[row.symbol] = reason
            elif execute(row.symbol, Side.BUY, row.quantity, row.rank):
                blocked.pop(row.symbol, None)
                return True
        return False

    if target.candidates and not target.stops_new_risk:
        while len(broker.holdings()) < 4 and fill_vacancy(21):
            pass
        for symbol, quantity, rank, _ in target.exits:
            if len(broker.holdings()) != 4 or result['replacements'] == 2:
                break
            reason = check_open(market, symbol, Side.SELL, quantity)
            if reason:
                blocked[symbol] = reason
                continue
            successor = False
            for row in target.candidates:
                if (row.rank >= rank or row.symbol in broker.holdings() or row.symbol in target.opening_slots
                        or row.symbol in native_rejected_buys):
                    continue
                reason = buy_reason(row, after_sale=(symbol, quantity))
                if reason:
                    blocked[row.symbol] = reason
                else:
                    successor = True
                    break
            if not successor:
                blocked[symbol] = 'NO_EXECUTABLE_HIGHER_RANKED_SUCCESSOR'
                continue
            if execute(symbol, Side.SELL, quantity, rank) and fill_vacancy(rank):
                result['replacements'] += 1

    holdings = broker.holdings()
    gross_close = sum((market.securities[symbol].raw_close * quantity
                       for symbol, quantity in holdings.items()), D(0))
    nav = gross_close + broker.cash()
    peak = max(D(previous.get('peak_nav', broker.opening_cash)), nav)
    drawdown = 1 - nav / peak
    result.update(
        status='PAPER_OBSERVED' if result['fills'] else 'PAPER_MARK_ONLY', holdings=holdings,
        holding_age={symbol: 1 if symbol in bought_today else previous['holding_age'][symbol] + 1
                     for symbol in holdings}, cash=broker.cash(), net_asset_value=nav,
        stock_exposure_fraction=gross_close / nav, max_close_weight=max(
            (market.securities[s].raw_close * q / nav for s, q in holdings.items()), default=D(0)),
        peak_nav=peak, drawdown=drawdown, stops_new_risk=target.stops_new_risk or drawdown >= STOP_DRAWDOWN,
        fees_cny=sum((D(fill['fee']) for fill in result['fills']), D(0)),
        slippage_cny=sum((D(fill['slippage_cny']) for fill in result['fills']), D(0)),
    )
    return result


class NativeOrders:
    def __init__(self, book):
        self.book = book
        self.fees = book.fees
        self.opening_cash = book.opening_cash

    def holdings(self):
        return {symbol: value.quantity for symbol, value in self.book.bundle.ledger.account.positions.items()
                if value.quantity}

    def cash(self):
        return self.book.bundle.ledger.account.cash

    def halt(self, reason):
        self.book.bundle.report_incident(reason)

    def execute(self, market, target_id, symbol, side, quantity, rank):
        quantity = int(quantity)
        row = market.securities[symbol]
        fill_price = open_fill_price(row, side)
        tick_rounding = ROUND_CEILING if side is Side.BUY else ROUND_FLOOR
        limit_price = (fill_price / row.price_tick).to_integral_value(rounding=tick_rounding) * row.price_tick
        bundle = self.book.bundle
        instrument = Instrument(symbol, row.exchange, 'STOCK', row.lot_size, row.price_tick)
        request = OrderRequest(f'FOUR:{target_id}:{symbol}:{side.value}', self.book.strategy_id,
                               self.book.strategy_id, symbol, side, limit_price, quantity,
                               market.observed_at, market.trading_day,
                               market.next_session if side is Side.BUY else None)
        context = RiskContext(bundle.ledger.account, {symbol: instrument},
                              {s: value.raw_open for s, value in market.securities.items()},
                              market.open_at, True, bundle.metrics.reconciliation_status == 'OK',
                              market.observed_at, sellable_quantities={
                                  symbol: bundle.sellability.sellable_quantity(symbol, market.trading_day)})
        order, _ = bundle.service.submit(request, context, now=market.observed_at)
        order_result = {'symbol': symbol, 'side': side.value, 'quantity': quantity,
                        'status': order.status.value, 'reason': order.rejection_reason,
                        'order_id': order.internal_order_id, 'candidate_rank': rank,
                        'protective_limit_price': limit_price}
        if order.status is not OrderStatus.ACCEPTED:
            return order_result, None
        trade, _ = bundle.gateway.fill(order, fill_key=f'FOUR-FILL:{target_id}:{symbol}:{side.value}',
                                       price=fill_price, quantity=quantity, now=market.observed_at)
        return dict(order_result, status=order.status.value), dict(
            asdict(trade), candidate_rank=rank, raw_open=row.raw_open,
            slippage_cny=abs(fill_price - row.raw_open) * quantity,
            fee_breakdown=asdict(self.fees.breakdown(side, fill_price, quantity)),
        )


class FourSeatBook(ForwardPaperBook):
    def __init__(self, *args, **kwargs):
        if kwargs.get('mode') is not RuntimeMode.PAPER:
            raise ValueError('Only isolated PAPER mode is permitted')
        super().__init__(*args, **kwargs)

    def _execute(self, target, session, previous):
        import json

        return outcome(target, session, NativeOrders(self), json.loads(previous[1]) if previous else None)


class FractionalOrders:
    """Analytical comparator with the same fee and open rules, omitting board lot rounding."""

    def __init__(self, opening_cash):
        self.strategy_id = 'historical-4-fractional'
        self.fees = P4_FEES
        self.opening_cash = opening_cash
        self._cash = opening_cash
        self._holdings = {}

    def holdings(self):
        return dict(self._holdings)

    def cash(self):
        return self._cash

    def halt(self, reason):
        pass

    def execute(self, market, target_id, symbol, side, quantity, rank):
        row = market.securities[symbol]
        price = open_fill_price(row, side)
        fees = self.fees.breakdown(side, price, quantity)
        if side is Side.BUY:
            self._cash -= quantity * price + fees.total
            self._holdings[symbol] = quantity
        else:
            self._cash += quantity * price - fees.total
            del self._holdings[symbol]
        order = {'symbol': symbol, 'side': side.value, 'quantity': quantity,
                 'candidate_rank': rank, 'status': 'FILLED', 'reason': None}
        return order, dict(order, price=price, raw_open=row.raw_open, fee=fees.total,
                           fee_breakdown=asdict(fees), slippage_cny=abs(price-row.raw_open)*quantity)
