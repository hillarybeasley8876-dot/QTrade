"""Advance isolated, genuinely prospective passive ETF PAPER accounts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date, datetime, time
from decimal import Decimal as D, ROUND_HALF_UP
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import etf_replay
from etf_replay import affordable_units, money


ROOT = Path(__file__).resolve().parent
SH = ZoneInfo("Asia/Shanghai")
CAPITAL = D(30000)
POLICIES = {
    "C03": {"sh510300": ".15", "sh510880": ".15", "sh518880": ".15", "sh511010": ".15"},
    "C07": {"sh510300": ".15", "sh511010": ".50", "sh518880": ".05"},
}
FUNDS = sorted(set().union(*(weights.keys() for weights in POLICIES.values())))
etf_replay.FEE = etf_replay._fees(etf_replay.POLICY, "2016-10-24", "2028-12-31")
FEE = etf_replay.FEE
SLIP = D(".0005")
TICK = D(".001")


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str, allow_nan=False)


def checked_calendar():
    data = json.loads((ROOT / "forward-calendar.json").read_bytes())
    sessions = data["sessions"]
    if sessions != sorted(set(sessions)) or sessions[0] != "2026-12-08":
        raise ValueError("Forward calendar identity is invalid")
    return sessions


def date_stamp(day, t):
    return datetime.combine(date.fromisoformat(day), t, SH)


def get_observed(root, day, calendar):
    if datetime.now(SH) < date_stamp(day, time(17, 0)):
        raise ValueError("The requested session is awaiting actual after-close data")
    accepted = root / "observed" / f"{day}.json"
    if accepted.exists():
        return json.loads(accepted.read_bytes())
    import acquire_etf as intake

    attempt = root / "captures" / day / datetime.now(SH).strftime("%H%M%S-%f")
    attempt.mkdir(parents=True, exist_ok=False)
    intake.ASOF = day
    with (ROOT / "dividend_payments.csv").open(encoding="utf-8", newline="") as source:
        payments = {}
        for row in csv.DictReader(source):
            row["cash_per_unit"] = float(row["cash_per_unit"])
            payments.setdefault(row["symbol"], {})[row["ex"]] = SimpleNamespace(**row)
    history = json.loads((ROOT / "calendar.json").read_bytes())
    full_calendar = sorted(set(history + calendar))
    pivot = full_calendar.index(day)
    if pivot < 1:
        raise ValueError("Previous session unavailable")
    prior = full_calendar[pivot - 1]

    def one(symbol):
        bar_url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol[2:]}.SS"
                   "?range=5d&interval=1d&events=div%2Csplits")
        archive = json.loads(intake.capture(attempt / f"{symbol}-yahoo.json", bar_url))["chart"]["result"][0]
        if archive["meta"]["symbol"] != symbol[2:] + ".SS" or archive["meta"]["currency"] != "CNY":
            raise ValueError("Yahoo market identifier or currency mismatch")
        timestamps = {datetime.fromtimestamp(stamp, SH).date().isoformat(): pos
                      for pos, stamp in enumerate(archive["timestamp"])}
        bars = archive["indicators"]["quote"][0]
        q_url = f"{intake.TENCENT}{symbol},day,{prior},{day},10,"
        qq = json.loads(intake.capture(attempt / f"{symbol}-qq.json", q_url).decode())
        selected = {row[0]: row for row in qq["data"][symbol]["day"] if row[0] in (day, prior)}
        if day not in timestamps or prior not in timestamps or set(selected) != {day, prior}:
            raise ValueError(f"No two-source market close for {symbol}/{day}")
        for check_day in (prior, day):
            for offset, field in enumerate(("open", "close", "high", "low"), 1):
                if abs(money(bars[field][timestamps[check_day]]) - D(selected[check_day][offset])) > D(".001"):
                    raise ValueError(f"Provider disagreement {symbol}/{check_day}/{field}")
        volume = int(bars["volume"][timestamps[day]])
        if volume <= 0 or abs(volume - float(selected[day][5]) * 100) >= 101:
            raise ValueError(f"Provider volume disagreement {symbol}/{day}")
        rights = intake.capture(attempt / f"{symbol}-rights.js", f"{intake.SOURCE}/{symbol}/hfq.js")
        events, split = intake.cash_events(rights, payments.get(symbol, {}), full_calendar)
        actionable = [e for e in events if e["ex"] >= calendar[0]]
        if any(e["pay"] is None or e["pay"] not in full_calendar for e in actionable):
            raise ValueError(f"Unknown ETF cash payment {symbol}")
        if any(event >= calendar[0] for event in split):
            raise ValueError(f"Fund split requires explicit reconciliation {symbol}")
        reference = D(selected[prior][2]) - sum((D(str(e["cash_per_unit"])) for e in actionable if e["ex"] == day), D(0))
        return symbol, {"open": selected[day][1], "close": selected[day][2],
                        "reference": str(reference), "volume": volume, "events": actionable}

    with ThreadPoolExecutor(4) as pool:
        rows = dict(pool.map(one, FUNDS))
    payload = {"market_day": day, "previous": prior, "available_at": datetime.now(SH).isoformat(),
               "quotes": rows, "source_sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                                                  for p in attempt.iterdir() if p.is_file()},
               "sources_directory": str(attempt.relative_to(root)), "live_trading_enabled": False}
    accepted.parent.mkdir(exist_ok=True)
    with accepted.open("x", encoding="utf-8") as stream:
        stream.write(encode(payload) + "\n")
    return payload


def frozen_config(account, first, calendar):
    history = ROOT / "native-final-v3" / "experiment_summary.csv"
    with history.open(newline="", encoding="utf-8") as file:
        gates = {row["strategy_id"]: row for row in csv.DictReader(file)}
    for bp in (5, 10, 15):
        receipt = gates[f"{account}_NATIVE_SL{bp}"]
        if (receipt["status"] != "COMPLETE_RESEARCH" or float(receipt["max_drawdown"]) > .10
                or float(receipt["net_profit_cny"]) <= 0):
            raise ValueError("Historical native pressure gate did not pass")
    hash_files = ("etf_replay.py", "native_etf.py", "forward_etf.py", "acquire_etf.py")
    return {"account": account, "mode": "PAPER", "cash": "30000", "first": first,
            "weights": POLICIES[account], "review_every_sessions": 60, "minimum_resize_cny": 1000,
            "risk_stop_drawdown": ".10", "broker_orders_enabled": False, "live_trading_enabled": False,
            "base_calendar_through": calendar[-1], "native_history_sha256": sha256(history.read_bytes()).hexdigest(),
            "source_sha256": {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in hash_files}}


def account_db(root, account):
    path = root / account
    path.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path / "paper.sqlite", timeout=10)
    conn.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS config(payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS targets(day TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions(day TEXT PRIMARY KEY, payload TEXT NOT NULL);
    """)
    return conn


def freeze_target(conn, config, portfolio, observed, execution, completed):
    now = datetime.now(SH)
    if now >= date_stamp(execution, time(9, 30)):
        return None
    if datetime.fromisoformat(observed["available_at"]) > now:
        raise ValueError("Cannot freeze from unobserved prices")
    if conn.execute("SELECT 1 FROM targets WHERE day=?", (execution,)).fetchone():
        return None
    review = completed % config["review_every_sessions"] == 0
    lots = {}
    if review and not portfolio.get("risk_stopped"):
        weight = config["weights"]
        nav = D(portfolio["nav_cny"])
        holdings = portfolio["holdings"]
        for symbol, value in weight.items():
            price = D(observed["quotes"][symbol]["close"])
            slipped = (price * (1 + SLIP)).quantize(TICK, rounding=ROUND_HALF_UP)
            qty = affordable_units(cash=nav * D(value), price=slipped, raw_limit=3_000_000,
                                   fees=FEE, session=observed["market_day"])
            opening_units = holdings.get(symbol, 0)
            change = qty - opening_units
            if change and (not opening_units or qty == 0 or abs(change) * price >= config["minimum_resize_cny"]):
                lots[symbol] = change
    target = {"account": config["account"], "signal": observed["market_day"], "execution": execution,
              "created_at": now.isoformat(), "market_sha256": sha256(encode(observed).encode()).hexdigest(),
              "signed_units": lots, "review": review}
    conn.execute("INSERT INTO targets VALUES (?,?)", (execution, encode(target)))
    return target


def initial_portfolio():
    return {"nav_cny": "30000", "cash_cny": "30000", "peak_nav_cny": "30000",
            "holdings": {}, "lots": {}, "receivable": [], "entitlements": [],
            "risk_stopped": False}


def settle(config, portfolio, prior, accepted, target, calendar):
    import native_etf
    from qlib.backtest.position import Position as NativePosition

    native_etf.FEE = FEE
    day, prev = accepted["market_day"], prior["market_day"]
    if accepted["previous"] != prev:
        raise ValueError("Noncontiguous shared market observations")
    marks = {s: {prev: float(q["close"]), day: float(accepted["quotes"][s]["close"])}
             for s, q in prior["quotes"].items()}
    trades = {s: {prev: {"volume": q["volume"]},
                  day: {**accepted["quotes"][s], "open": float(accepted["quotes"][s]["open"]),
                        "reference": float(accepted["quotes"][s]["reference"]), "tradable": True}}
              for s, q in prior["quotes"].items()}
    events = {symbol: accepted["quotes"][symbol]["events"] for symbol in FUNDS}
    market = SimpleNamespace(days=calendar, marks=marks, trades=trades, events=events)
    book = native_etf.NativeBook(market)
    book.cash, book.nav = D(portfolio["cash_cny"]), D(portfolio["nav_cny"])
    book.peak = D(portfolio["peak_nav_cny"])
    book.holdings = dict(portfolio["holdings"])
    book.receivable = {(s, ex): D(value) for s, ex, value in portfolio["receivable"]}
    book.owned_on_record = {(s, ex): count for s, ex, count in portfolio["entitlements"]}
    positions = {s: {"amount": qty, "price": float(marks[s][prev])} for s, qty in book.holdings.items()}
    book.position = NativePosition(float(book.cash), position_dict=positions)
    for symbol, lots in portfolio["lots"].items():
        for entry, qty in lots:
            book.fifo.fill(symbol, 1, qty, entry, 1.)
    # An ex-date may only be learned on the next observation. Recover entitlement from
    # the prior confirmed record-close holdings only when the published record day agrees.
    for symbol, records in events.items():
        for event in records:
            if event["record"] == prev and event["ex"] == day:
                book.owned_on_record[symbol, day] = book.holdings.get(symbol, 0)
    book.settle_rights(day)
    rejected = {}
    orders = target["signed_units"] if target and not portfolio["risk_stopped"] else {}
    if target:
        freeze = datetime.fromisoformat(target["created_at"])
        if (target["signal"] != prev or target["execution"] != day
                or not datetime.fromisoformat(prior["available_at"]) <= freeze < date_stamp(day, time(9, 30))
                or target["market_sha256"] != sha256(encode(prior).encode()).hexdigest()):
            raise ValueError("Prospective target and source clock do not agree")
    for symbol, amount in sorted(orders.items(), key=lambda row: (row[1] > 0, row[0])):
        side = 1 if amount > 0 else -1
        price, capacity, reason = book.terms(day, symbol, prev, side, SLIP)
        if reason:
            rejected[symbol] = reason
            continue
        qty = min(abs(amount), capacity)
        if side == 1:
            cap = max(D(0), book.nav * D(".50") / price - book.holdings.get(symbol, 0))
            gross = sum((qty * money(trades[s][day]["open"]) for s, qty in book.holdings.items()), D(0))
            budget = sum((D(x) for x in config["weights"].values()), D(0))
            left = max(D(0), book.nav * budget - gross)
            qty = min(qty, int(cap // 100) * 100, int((left / price) // 100) * 100,
                      affordable_units(cash=book.cash, price=price, raw_limit=qty, fees=FEE, session=day))
        if not qty:
            rejected[symbol] = "CASH_LOT_POSITION_OR_PREVIOUS_VOLUME"
            continue
        count = len(book.fills)
        book.fill(day, symbol, qty, price, side, prev)
        if len(book.fills) == count:
            rejected[symbol] = "NATIVE_RISK"
    book.record_rights(day)
    marked = sum((qty * money(marks[s][day]) for s, qty in book.holdings.items()), D(0))
    nav = book.cash + marked + sum(book.receivable.values(), D(0))
    peak = max(book.peak, nav)
    return {"session": day, "observed_at": accepted["available_at"], "mode": "PAPER",
            "risk_stopped": portfolio["risk_stopped"] or 1 - nav / peak >= D(".10"),
            "cash_cny": book.cash, "nav_cny": nav, "peak_nav_cny": peak, "holdings": book.holdings,
            "receivable": [(s, ex, value) for (s, ex), value in book.receivable.items()],
            "entitlements": [(s, ex, count) for (s, ex), count in book.owned_on_record.items()],
            "lots": {s: [(lot.entry_session, lot.quantity) for lot in book.fifo.lots[s]]
                     for s in book.fifo.names()},
            "net_pnl_cny": nav - CAPITAL, "day_pnl_cny": nav - D(portfolio["nav_cny"]),
            "fees_cny": sum((row["fee"] for row in book.fills), D(0)),
            "status": "PAPER_SETTLED" if target else "MARK_ONLY_MISSING_PROSPECTIVE_TARGET",
            "fills": book.fills, "rejected": rejected, "live_trading_enabled": False}


def cycle(root, initialize):
    calendar = checked_calendar()
    trade_day = datetime.now(SH).date().isoformat()
    if trade_day not in calendar:
        print("WAITING_TRADING_DAY_OR_OFFICIAL_CALENDAR")
        return
    current = get_observed(root, trade_day, calendar)
    following = calendar.index(trade_day) + 1
    latest_target = calendar[following] if following < len(calendar) else None
    for account in POLICIES:
        with account_db(root, account) as conn:
            conn.execute("BEGIN IMMEDIATE")
            saved = conn.execute("SELECT payload FROM config").fetchone()
            if not saved:
                if not initialize or latest_target is None:
                    raise ValueError("Explicit account initialization and future calendar required")
                cfg = frozen_config(account, latest_target, calendar)
                conn.execute("INSERT INTO config VALUES (?)", (encode(cfg),))
            else:
                cfg = json.loads(saved[0])
                for name, pin in cfg["source_sha256"].items():
                    if sha256((ROOT / name).read_bytes()).hexdigest() != pin:
                        raise ValueError("Frozen sources changed. Escalate before restarting account")
            row = conn.execute("SELECT day,payload FROM sessions ORDER BY day DESC LIMIT 1").fetchone()
            state = json.loads(row[1]) if row else initial_portfolio()
            count = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            if count < 60 and trade_day >= cfg["first"] and (not row or row[0] < trade_day):
                previous_day = current["previous"]
                if row and row[0] != previous_day:
                    raise ValueError("Prior session still needs reconciliation")
                prev_path = root / "observed" / f"{previous_day}.json"
                if not prev_path.exists():
                    raise ValueError("No prior actual market evidence")
                prior = json.loads(prev_path.read_bytes())
                target = conn.execute("SELECT payload FROM targets WHERE day=?", (trade_day,)).fetchone()
                state = settle(cfg, state, prior, current, json.loads(target[0]) if target else None, calendar)
                conn.execute("INSERT INTO sessions VALUES (?,?)", (trade_day, encode(state)))
                count += 1
            target = freeze_target(conn, cfg, state, current, latest_target, count) if latest_target and count < 60 else None
            print(encode({"config": cfg, "completed": count, "state": state, "new_target": target}), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--initialize", action="store_true")
    cli.add_argument("--observe-only", action="store_true")
    args = cli.parse_args()
    if os.environ.get("LIVE_TRADING_ENABLED") != "false" or not args.root.resolve().is_relative_to(ROOT):
        raise ValueError("Independent PAPER root with live trading explicitly disabled required")
    if args.observe_only:
        calendar = checked_calendar()
        day = datetime.now(SH).date().isoformat()
        if day in calendar:
            accepted = get_observed(args.root, day, calendar)
            print(encode({"session": day, "available_at": accepted["available_at"],
                          "accepted_symbols": sorted(accepted["quotes"])}), flush=True)
        else:
            print("WAITING_TRADING_DAY_OR_OFFICIAL_CALENDAR")
    else:
        cycle(args.root, args.initialize)
