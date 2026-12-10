"""Research-only next-open ETF rotation using original prices and cash rights."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from decimal import Decimal as D, ROUND_HALF_UP
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from qtrade.research.personal_etf_benchmark import _fees, affordable_units, POLICY

CAPITAL = D(30000)
TICK = D(".001")
FEN = D(".01")
FEE = _fees(POLICY, "2016-10-24", "2026-12-07")


@dataclass(frozen=True)
class Rules:
    name: str
    formula: str
    duration: int = 20
    review: int = 5
    slots: int = 2
    budget: float = .6
    buffer: int = 2
    min_trade: int = 1000
    hold: int = 5
    cap: float = .5
    slip_bp: int = 5
    gate: bool = True


BASELINES = [
    Rules("C00", "cash", review=9999, budget=0, gate=False),
    Rules("C01", "broad", review=9999, slots=1, budget=1, cap=1, gate=False),
    Rules("C02", "broad", review=9999, slots=1, budget=.6, cap=.6, gate=False),
    Rules("C03", "static", review=60, slots=4, hold=0, gate=False),
    Rules("C04", "defensive", review=60, slots=3, budget=.7, hold=0, gate=False),
    Rules("C05", "broad_trend", slots=1, budget=.6, cap=.6, gate=False),
    Rules("C06", "diversified", review=60, slots=3, budget=.9, hold=0, gate=False),
    Rules("C07", "defensive_lots", review=60, slots=3, budget=.7, hold=0, gate=False),
]
TRADITIONAL = [
    Rules("E01", "momentum"), Rules("E01_H10", "momentum", 10), Rules("E01_H60", "momentum", 60),
    Rules("E02", "dual"), Rules("E02_MA", "dual_ma"), Rules("E03", "risk_adj"),
    Rules("E03_H60", "risk_adj", 60), Rules("E03_TREND", "risk_trend"),
    Rules("E04", "multi"), Rules("E04_H10", "multi_short"), Rules("E05", "pullback", 5),
    Rules("E05_H3", "pullback", 3), Rules("E06", "defensive_rotation"),
    Rules("E07", "lowvol_trend"), Rules("E07_LOWVOL", "lowvol"), Rules("E02_NOBUFFER", "dual", buffer=0),
]


class Market:
    def __init__(self, root, calendar_path, first, last):
        self.blocked = {}
        manifest = json.loads((root / "coverage.json").read_bytes())
        calendar = json.loads(calendar_path.read_bytes())
        # Earlier raw bars supply warm-up, while active orders begin on 'first'.
        self.days = [day for day in calendar if day <= last]
        self.start = self.days.index(first)
        self.events, self.categories, self.bars = {}, {}, {}
        for entry in manifest["funds"]:
            symbol = entry["symbol"]
            horizon_start = self.days[max(0, self.start - 125)]
            gaps = [d for d in (*entry.get("unconfirmed_pay_sessions", []), *entry.get("split_sessions", []))
                    if horizon_start <= d <= last]
            if entry["status"] != "ADMITTED_RESEARCH" or gaps:
                self.blocked[symbol] = gaps or [entry.get("reason")]
                continue
            bars = pd.read_parquet(root / f"{symbol}.parquet").reindex(self.days)
            events = [e for e in entry["cash_events"] if horizon_start <= e["ex"] <= last]
            cash = pd.Series({e["ex"]: e["cash_per_unit"] for e in events}, dtype=float)
            self.events[symbol] = events
            self.categories[symbol] = entry["category"]
            bars["tr_close"] = ((bars["close"] + cash.reindex(self.days).fillna(0)) /
                                bars["close"].ffill().shift(1)).fillna(1).cumprod().where(bars["close"].notna())
            bars["adjusted_open"] = bars["tr_close"] * bars["open"] / bars["close"]
            bars["reference"] = bars["close"].ffill().shift() - cash.reindex(self.days).fillna(0)
            events_in_scope = bars["reference"].gt(0) & bars["open"].gt(0) & bars["volume"].gt(0)
            bars["tradable"] = events_in_scope
            self.bars[symbol] = bars
        self.symbols = tuple(self.bars)
        self.close = self.panel("close")
        self.total = self.panel("tr_close")
        self.open = self.panel("adjusted_open")
        self.amount = self.panel("amount").rolling(20, min_periods=20).mean()
        day_valid = self.close.notna()
        self.eligible = (day_valid.rolling(120, min_periods=120).sum().ge(115)
                         & self.amount.ge(10_000_000) & self.panel("tradable").fillna(False))
        self.trades = {symbol: self.bars[symbol][["open", "reference", "volume", "tradable"]].to_dict("index")
                       for symbol in self.symbols}
        self.marks = {symbol: self.bars[symbol]["close"].to_dict() for symbol in self.symbols}

    def panel(self, field):
        return pd.DataFrame({symbol: quotes[field] for symbol, quotes in self.bars.items()}, index=self.days)


def signals(market):
    prices = market.total
    rates = {k: prices.pct_change(k, fill_method=None) for k in (3, 5, 10, 20, 60)}
    vol = {k: prices.pct_change(fill_method=None).rolling(k).std() for k in (20, 60)}
    ma60 = prices.gt(prices.rolling(60).mean())
    return rates, vol, ma60


def score_matrix(ingredients, rules):
    rates, vol, ma60 = ingredients
    r20, r60 = rates[20], rates[60]
    rank = lambda values: values.rank(axis=1, pct=True)
    match rules.formula:
        case "momentum": return rates[rules.duration]
        case "dual": return r20.where(r60.gt(0))
        case "dual_ma": return r20.where(ma60)
        case "risk_adj" | "risk_trend":
            k = rules.duration
            z = rates[k] / (vol[k] * np.sqrt(k)).clip(lower=1e-5)
            return z.where(r60.gt(0)) if rules.formula == "risk_trend" else z
        case "multi": return (rank(r20) + rank(r60)) / 2
        case "multi_short": return (rank(rates[10]) + rank(r20) + rank(r60)) / 3
        case "pullback": return -rates[rules.duration].where(r60.gt(0))
        case "defensive_rotation": return ((rank(r60) + rank(r20)) / 2).where(r60.gt(0) & r20.gt(0))
        case "lowvol_trend": return ((rank(-vol[20]) + rank(r60)) / 2).where(r20.gt(0))
        case "lowvol": return -vol[20].where(r20.gt(0))
        case "broad_trend": return r20.where(ma60)
        case _: return r20


def money(value):
    return D(str(round(float(value), 3)))


class Book:
    def __init__(self, market):
        self.market = market
        self.cash, self.nav, self.peak = CAPITAL, CAPITAL, CAPITAL
        self.holdings, self.entered, self.last_marks = {}, {}, {}
        self.receivable, self.owned_on_record = {}, {}
        self.fills, self.days = [], []
        self.rejected = Counter()
        self.risk_stop = None
        self.events = {"ex": {}, "pay": {}, "record": {}}
        for symbol, rights in market.events.items():
            for event in rights:
                for name, schedule in self.events.items():
                    schedule.setdefault(event[name], []).append((symbol, event))

    def terms(self, day, symbol, previous, order_sign, slip):
        quote = self.market.trades[symbol][day]
        if not quote["tradable"] or not np.isfinite(quote["open"]):
            return None, 0, "OPEN_OR_TRADABILITY_UNKNOWN"
        prev = self.market.trades[symbol][previous]
        if not np.isfinite(prev["volume"]) or prev["volume"] <= 0:
            return None, 0, "PRIOR_CAPACITY_UNKNOWN"
        if symbol == "sz159915" and day >= "2020-08-24":
            band = D(".20")
        else:
            band = D(".10")
        spot = money(quote["open"])
        reference = money(quote["reference"])
        limit = (reference * (1 + order_sign * band)).quantize(TICK, rounding=ROUND_HALF_UP)
        contracted = (spot * (1 + order_sign * slip)).quantize(TICK, rounding=ROUND_HALF_UP)
        if (spot - limit) * order_sign >= 0 or (contracted - limit) * order_sign > 0:
            return None, 0, "AT_DIRECTIONAL_PRICE_LIMIT"
        return contracted, int(prev["volume"] // 10000) * 100, None

    def fill(self, day, symbol, quantity, price, side, signal):
        notional = price * quantity
        fee = FEE.calculate(notional, int(side == 1), day)["total"]
        units = self.holdings.get(symbol, 0) + quantity * side
        cash = self.cash - notional * side - fee
        if cash < 0 or units < 0:
            raise ValueError("Unsafe fee accounting")
        self.cash = cash
        if units:
            self.holdings[symbol] = units
        else:
            self.holdings.pop(symbol)
        self.fills.append({"session": day, "signal": signal, "symbol": symbol, "side": side,
                           "units": quantity, "price": price, "fee": fee, "notional": notional})

    def settle_rights(self, day):
        for symbol, event in self.events["ex"].get(day, []):
            key = (symbol, event["ex"])
            amount = self.owned_on_record.get(key, 0) * D(str(event["cash_per_unit"]))
            self.receivable[key] = amount.quantize(FEN, rounding=ROUND_HALF_UP)
        for symbol, event in self.events["pay"].get(day, []):
            self.cash += self.receivable.pop((symbol, event["ex"]), D(0))

    def record_rights(self, day):
        for symbol, event in self.events["record"].get(day, []):
            self.owned_on_record[symbol, event["ex"]] = self.holdings.get(symbol, 0)


def choose(model, market, scores, day_index, book):
    day = market.days[day_index]
    if model.formula == "cash":
        return {}
    if model.formula in {"broad", "broad_trend"}:
        eligible = "sh510300" in market.symbols and bool(market.eligible.loc[day, "sh510300"])
        if model.formula == "broad_trend":
            eligible &= np.isfinite(scores.loc[day, "sh510300"])
        return {"sh510300": model.budget} if eligible else {}
    if model.formula in {"static", "defensive", "diversified", "defensive_lots"}:
        banks = {"static": {"sh510300": .15, "sh510880": .15, "sh518880": .15, "sh511010": .15},
                 "defensive": {"sh510300": .30, "sh511010": .30, "sh518880": .10},
                 "diversified": {"sh510300": .40, "sh511010": .30, "sh518880": .20},
                 "defensive_lots": {"sh510300": .15, "sh511010": .50, "sh518880": .05}}
        return {symbol: weight for symbol, weight in banks[model.formula].items() if symbol in market.symbols
                and bool(market.eligible.loc[day, symbol])}

    ranked = scores.iloc[day_index].where(market.eligible.iloc[day_index]).dropna().sort_values(
        ascending=False, kind="stable").index.tolist()
    nominal = min(model.cap, model.budget / model.slots)
    if model.formula == "defensive_rotation":
        leaders, categories = [], set()
        for symbol in ranked:
            category = market.categories[symbol]
            category = "equity" if category in ("broad", "sector", "style") else category
            if category not in categories:
                leaders.append(symbol)
                categories.add(category)
        ranked = leaders
    held = [symbol for symbol in book.holdings
            if symbol in ranked[:model.slots + model.buffer] or day_index - book.entered[symbol] < model.hold]
    for symbol in ranked:
        if len(held) >= model.slots:
            break
        price = market.marks[symbol][day]
        if symbol in held:
            continue
        if money(price) * 100 + D(5) > book.nav * D(str(nominal)):
            book.rejected["SIGNAL_BELOW_ONE_LOT"] += 1
            continue
        held.append(symbol)
    return {symbol: nominal for symbol in held[:model.slots]}


def replay(market, rules, scores, exposure=None, book_class=Book):
    book = book_class(market)
    slip = D(rules.slip_bp) / D(10000)
    halt_reason = None
    for i in range(market.start, len(market.days)):
        day, signal = market.days[i], market.days[i - 1]
        book.settle_rights(day)
        if any(not np.isfinite(market.marks[symbol][day]) for symbol in book.holdings):
            halt_reason = "MISSING_HELD_RAW_CLOSE:" + day
            break
        beginning_cash = book.cash
        start_count = len(book.fills)
        if not book.risk_stop and (i - market.start) % rules.review == 0:
            target = choose(rules, market, scores, i - 1, book)
            if exposure is not None:
                weight = exposure.get(signal, D(0))
                target = {"sh510300": float(weight)} if weight > 0 else {}
            desired = {}
            for symbol, w in target.items():
                raw = market.marks[symbol][signal]
                known = book.holdings.get(symbol, 0)
                if not np.isfinite(raw):
                    desired[symbol] = known
                    continue
                price = (money(raw) * (1 + slip)).quantize(TICK, rounding=ROUND_HALF_UP)
                total = book.nav * D(str(w))
                desired[symbol] = affordable_units(cash=total, price=price, raw_limit=3_000_000,
                                                   fees=FEE, session=signal)
                if not known and not desired[symbol]:
                    book.rejected["ALLOCATION_BELOW_ONE_LOT"] += 1
                if known and rules.formula not in {
                        "static", "defensive", "diversified", "defensive_lots", "broad_trend"} and exposure is None:
                    desired[symbol] = known
            intended = {s: desired.get(s, 0) - book.holdings.get(s, 0)
                        for s in set(book.holdings) | set(desired)}
            for side in (-1, 1):
                for symbol in sorted(intended, key=lambda s: (-target.get(s, 0), s)):
                    change = intended[symbol]
                    if change * side <= 0:
                        continue
                    have = book.holdings.get(symbol, 0)
                    if (side == 1 and have == 0 and len(book.holdings) >= rules.slots):
                        book.rejected["SELL_FAILED_SLOT_RETAINED"] += 1
                        continue
                    if side == -1 and have and i - book.entered[symbol] < 1:
                        book.rejected["T_PLUS_ONE"] += 1
                        continue
                    raw_signal = market.marks[symbol][signal]
                    if have and symbol in target and np.isfinite(raw_signal) and abs(change) * money(raw_signal) < rules.min_trade:
                        continue
                    price, cap, reason = book.terms(day, symbol, signal, side, slip)
                    if reason:
                        book.rejected[reason] += 1
                        continue
                    qty = min(abs(change), cap)
                    if side == 1:
                        qty = min(qty, affordable_units(cash=book.cash, price=price, raw_limit=qty,
                                                         fees=FEE, session=day))
                        # Gaps may consume the per-name or total budget. Size only downward.
                        if rules.formula not in {"broad", "allocated_comparison"}:
                            per_name = max(D(0), book.nav * D(str(rules.cap)) / price - have)
                            qty = min(qty, int(per_name // 100) * 100)
                            gross = D(0)
                            for name, units in book.holdings.items():
                                mark = market.trades[name][day]["open"]
                                if not np.isfinite(mark):
                                    mark = market.marks[name][signal]
                                if not np.isfinite(mark):
                                    raise ValueError("Portfolio exposure cannot be verified at execution")
                                gross += units * money(mark)
                            remaining = max(D(0), book.nav * D(str(rules.budget)) - gross)
                            qty = min(qty, int((remaining / price) // 100) * 100)
                        if not qty:
                            book.rejected["CASH_OR_CAP"] += 1
                            continue
                        if not have:
                            book.entered[symbol] = i
                    if qty:
                        book.fill(day, symbol, qty, price, side, signal)
        book.record_rights(day)
        invested = sum((qty * money(market.marks[symbol][day]) for symbol, qty in book.holdings.items()), D(0))
        claims = sum(book.receivable.values(), D(0))
        book.nav = book.cash + claims + invested
        book.peak = max(book.peak, book.nav)
        dd = 1 - book.nav / book.peak
        session_fills = book.fills[start_count:]
        if rules.gate and dd >= D(".10") and book.risk_stop is None:
            book.risk_stop = day
        book.days.append({"session": day, "nav_cny": book.nav, "cash_cny": book.cash,
                          "receivable_cny": claims, "stock_exposure_fraction": invested / book.nav,
                          "drawdown": dd, "risk_stopped": book.risk_stop is not None,
                          "assets": "|".join(f"{symbol}:{qty}" for symbol, qty in sorted(book.holdings.items())),
                          "fee_cny": sum((f["fee"] for f in session_fills), D(0)),
                          "turnover_cny": sum((f["notional"] for f in session_fills), D(0)),
                          "fills": len(session_fills), "cash_at_open": beginning_cash})
    return book, halt_reason


def compile_metrics(book, rules, missing, first, last, window):
    days = pd.DataFrame(book.days)
    fees, turnover = sum(days["fee_cny"], D(0)), sum(days["turnover_cny"], D(0))
    end = days.iloc[-1]
    return {
        "strategy_id": rules.name, "window": window, "start": first, "end": last,
        "last_settled": end.session, "sessions": len(days),
        "status": "PREFIX_ONLY" if missing else "COMPLETE_RESEARCH",
        "missing_or_stop_note": missing or "", "risk_stop_first": book.risk_stop,
        "net_profit_cny": float(end.nav_cny - CAPITAL), "nav_cny": float(end.nav_cny),
        "final_return": float(end.nav_cny / CAPITAL - 1), "max_drawdown": float(max(days.drawdown)),
        "fee_cny": float(fees), "fill_count": len(book.fills), "turnover_cny": float(turnover),
        "mean_exposure": float(days.stock_exposure_fraction.mean()),
        "risk_stopped_days": int(days.risk_stopped.sum()), "rejections": json.dumps(book.rejected),
        "parameters": json.dumps(asdict(rules)),
    }


def execute(market, window, ruleset, scores, output, book_class=Book):
    output.mkdir(parents=True, exist_ok=True)
    result = []
    for rule in ruleset:
        matrix = scores[rule.name]
        book, missing = replay(market, rule, matrix, book_class=book_class)
        record = compile_metrics(book, rule, missing, market.days[market.start], market.days[-1], window)
        result.append(record)
        pd.DataFrame(book.days).to_csv(output / f"{rule.name}-daily.csv", index=False)
        fields = ["session", "signal", "symbol", "side", "units", "price", "fee", "notional"]
        if book.fills and "native_order_id" in book.fills[0]:
            fields.extend(["native_order_id", "native_order_status"])
        pd.DataFrame(book.fills, columns=fields).to_csv(output / f"{rule.name}-fills.csv", index=False)
    (output / "market-restrictions.json").write_text(json.dumps({
        "available": market.symbols, "blocked": market.blocked, "calendar_length": len(market.days)},
        indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "calendar", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("first")
    cli.add_argument("last")
    cli.add_argument("--baselines-only", action="store_true")
    args = cli.parse_args()
    market = Market(args.data, args.calendar, args.first, args.last)
    ingredients = signals(market)
    rules = BASELINES if args.baselines_only else BASELINES + TRADITIONAL
    scores = {rule.name: score_matrix(ingredients, rule) for rule in rules}
    rows = execute(market, args.first + "/" + args.last, rules, scores, args.output)
    pd.DataFrame(rows).to_csv(args.output / "experiment_summary.csv", index=False)
