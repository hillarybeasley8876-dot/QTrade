"""Independent prospective cash and 60% 510300 buy-and-hold references."""

import argparse
from contextlib import closing
import csv
from datetime import datetime, time
from decimal import Decimal as D, ROUND_HALF_UP
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from forward_etf import CAPITAL, FEE, SH, SLIP, TICK, affordable_units, checked_calendar, date_stamp, encode


CODE = "sh510300"


def read(path):
    return json.loads(path.read_bytes())


def latest_common(root):
    accounts = {}
    for account in ("C03", "C07"):
        database = (root / account / "paper.sqlite").resolve()
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as con:
            accounts[account] = {day: json.loads(payload) for day, payload in con.execute(
                "SELECT day,payload FROM sessions")}
    days = sorted(accounts["C03"].keys() & accounts["C07"].keys())
    return days, accounts


def initialize(root):
    target = read(root / "observed/2026-12-08.json")
    first = "2026-12-09"
    now = datetime.now(SH)
    if now >= date_stamp(first, time(9, 30)) or now < datetime.fromisoformat(target["available_at"]):
        raise ValueError("Reference first order missed its prospective clock")
    close = D(target["quotes"][CODE]["close"])
    plan_price = (close * (1 + SLIP)).quantize(TICK, rounding=ROUND_HALF_UP)
    units = affordable_units(cash=CAPITAL * D(".6"), price=plan_price, raw_limit=3000000, fees=FEE,
                             session=target["market_day"])
    with (root / "reference-config.json").open("x", encoding="utf-8") as file:
        file.write(encode({"first": first, "prior": target["market_day"], "frozen_at": now.isoformat(),
                           "symbol": CODE, "frozen_units": units, "weight": ".60",
                           "source_sha256": sha256(encode(target).encode()).hexdigest()}) + "\n")


def performance(values):
    peak, worst_drawdown = CAPITAL, D(0)
    for nav in values:
        peak = max(peak, nav)
        worst_drawdown = max(worst_drawdown, 1 - nav / peak)
    final = values[-1]
    return {"nav_cny": final, "net_pnl_cny": final - CAPITAL, "net_return": final / CAPITAL - 1,
            "max_drawdown": worst_drawdown}


def checkpoint(root, rows, accounts, count):
    paired = rows[:count]
    last = paired[-1]
    reference = performance([row["broad_60_nav"] for row in paired])
    benchmark_fees = sum((row["broad_60_fee"] for row in paired), D(0))
    summary = {
        "mode": "PAPER", "sessions": count, "first_session": paired[0]["session"],
        "last_session": last["session"], "purpose": "OPERATIONS" if count == 20 else "PERFORMANCE",
        "cash_reference": {**performance([CAPITAL]), "fees_cny": D(0)},
        "broad_60_reference": {**reference, "shares": last["broad_60_shares"], "fees_cny": benchmark_fees},
        "accounts": {},
    }
    for account, ledger in accounts.items():
        states = [ledger[row["session"]] for row in paired]
        summary["accounts"][account] = {
            **performance([D(state["nav_cny"]) for state in states]),
            "cash_cny": D(states[-1]["cash_cny"]), "holdings": states[-1]["holdings"],
            "excess_vs_broad_60_cny": last[f"{account}_excess"],
            "fees_cny": sum((D(state["fees_cny"]) for state in states), D(0)),
            "fills": sum(len(state["fills"]) for state in states),
            "rejections": sum(len(state["rejected"]) for state in states),
            "risk_stopped_sessions": sum(state["risk_stopped"] for state in states),
            "mark_only_without_target": [state["session"] for state in states
                                         if state["status"] == "MARK_ONLY_MISSING_PROSPECTIVE_TARGET"],
        }
    path = root / f"checkpoint-{count}.json"
    encoded = encode(summary) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise ValueError(f"Previously issued {count}-session checkpoint disagrees with the ledger")
        return
    with path.open("x", encoding="utf-8") as file:
        file.write(encoded)
    print(encoded, end="", flush=True)


def report(root):
    cfg = read(root / "reference-config.json")
    previous = read(root / "observed" / f"{cfg['prior']}.json")
    if sha256(encode(previous).encode()).hexdigest() != cfg["source_sha256"]:
        raise ValueError("Reference source changed")
    frozen_at = datetime.fromisoformat(cfg["frozen_at"])
    if not datetime.fromisoformat(previous["available_at"]) <= frozen_at < date_stamp(cfg["first"], time(9, 30)):
        raise ValueError("Reference was not frozen before its first execution")
    days, accounts = latest_common(root)
    if not days:
        print("PAPER_REFERENCES_AWAIT_FIRST_SETTLEMENT")
        return
    calendar = checked_calendar()
    start = calendar.index(cfg["first"])
    if days != calendar[start:start + len(days)] or len(days) > 60:
        raise ValueError("Unexpected paired PAPER window")
    cash, units, fees = CAPITAL, 0, D(0)
    rows, claims = [], {}
    for day in days:
        received = read(root / "observed" / f"{day}.json")
        if received["market_day"] != day or received["previous"] != previous["market_day"]:
            raise ValueError("Benchmark has a missing market session")
        for ledger in accounts.values():
            session = ledger[day]
            if (session["session"] != day or session["mode"] != "PAPER"
                    or session["live_trading_enabled"] is not False or session["observed_at"] != received["available_at"]):
                raise ValueError(f"Paired PAPER settlement does not match the market observation: {day}")
        quote = received["quotes"][CODE]
        events = quote["events"]
        for event in events:
            if event["ex"] == day:
                if event["record"] != previous["market_day"]:
                    raise ValueError("Reference record-date shares unavailable")
                claims[event["ex"]] = (D(str(event["cash_per_unit"])) * units).quantize(D(".01"),
                                                                                        rounding=ROUND_HALF_UP)
            if event["pay"] == day:
                cash += claims.pop(event["ex"], D(0))
        fee = D(0)
        if day == cfg["first"]:
            opening, ref = D(quote["open"]), D(quote["reference"])
            if opening < (ref * D("1.10")).quantize(TICK, rounding=ROUND_HALF_UP):
                price = (opening * (1 + SLIP)).quantize(TICK, rounding=ROUND_HALF_UP)
                capacity = (previous["quotes"][CODE]["volume"] // 10000) * 100
                units = min(cfg["frozen_units"], capacity,
                            affordable_units(cash=cash, price=price, raw_limit=cfg["frozen_units"],
                                             fees=FEE, session=day))
                notional = price * units
                fee = FEE.calculate(notional, 1, day)["total"]
                cash -= notional + fee
                fees += fee
        benchmark = cash + units * D(quote["close"]) + sum(claims.values(), D(0))
        c03 = D(accounts["C03"][day]["nav_cny"])
        c07 = D(accounts["C07"][day]["nav_cny"])
        rows.append({"session": day, "cash_benchmark": CAPITAL, "broad_60_nav": benchmark,
                     "broad_60_cash": cash, "broad_60_shares": units, "broad_60_fee": fee,
                     "C03_nav": c03, "C07_nav": c07, "C03_excess": c03 - benchmark, "C07_excess": c07 - benchmark})
        previous = received
    temp = root / "paired-daily.csv.pending"
    with temp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(root / "paired-daily.csv")
    for count in (20, 60):
        if len(rows) >= count:
            checkpoint(root, rows, accounts, count)
    print(encode({"sessions": len(rows), "paired": rows[-1], "benchmark_costs": fees}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--initialize", action="store_true")
    args = cli.parse_args()
    if args.initialize:
        initialize(args.root)
    report(args.root)
