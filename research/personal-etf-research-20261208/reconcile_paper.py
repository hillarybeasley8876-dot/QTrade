"""Append missed PAPER settlements using original targets and actual observations."""

import argparse
from contextlib import closing
from datetime import datetime, time
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3

import forward_etf as paper


def outstanding(conn, account, calendar, today):
    row, = conn.execute("SELECT payload FROM config").fetchall()
    config = json.loads(row[0])
    if (config["account"] != account or config["mode"] != "PAPER"
            or config["live_trading_enabled"] is not False or config["broker_orders_enabled"] is not False):
        raise ValueError(f"Invalid PAPER identity for {account}")
    for name, pin in config["source_sha256"].items():
        if sha256((paper.ROOT / name).read_bytes()).hexdigest() != pin:
            raise ValueError(f"Frozen source changed: {name}")
    expected = calendar[calendar.index(config["first"]):][:60]
    settled = [day for day, in conn.execute("SELECT day FROM sessions ORDER BY day")]
    if settled != expected[:len(settled)] or any(day > today for day in settled):
        raise ValueError(f"Noncontiguous settled calendar for {account}")
    return config, [day for day in expected[len(settled):] if day < today]


def accepted_market(root, day):
    observation = json.loads((root / "observed" / f"{day}.json").read_bytes())
    accepted = datetime.fromisoformat(observation["available_at"])
    if (observation["market_day"] != day or observation["live_trading_enabled"] is not False
            or not paper.date_stamp(day, time(17)) <= accepted <= datetime.now(paper.SH)):
        raise ValueError(f"Invalid market observation clock for {day}")
    capture = root / observation["sources_directory"]
    hashes = observation["source_sha256"]
    payloads = {f"{symbol}-{source}" for symbol in paper.FUNDS
                for source in ("yahoo.json", "qq.json", "rights.js")}
    expected_files = payloads | {f"{name}.json" for name in payloads}
    if (not capture.resolve().is_relative_to((root / "captures" / day).resolve())
            or set(hashes) != expected_files
            or any(sha256((capture / name).read_bytes()).hexdigest() != pin for name, pin in hashes.items())):
        raise ValueError(f"Market source hashes do not agree for {day}")
    return observation


def observe(root, calendar, today):
    pending = set()
    for account in paper.POLICIES:
        database = (root / account / "paper.sqlite").resolve()
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as conn:
            _, dates = outstanding(conn, account, calendar, today)
            pending.update(dates)
    for day in sorted(pending):
        prior = calendar[calendar.index(day) - 1]
        paper.get_observed(root, prior, calendar)
        paper.get_observed(root, day, calendar)
        accepted_market(root, prior)
        accepted_market(root, day)
    return sorted(pending)


def settle(root, calendar, today):
    for account in paper.POLICIES:
        with closing(paper.account_db(root, account)) as conn:
            while True:
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    config, days = outstanding(conn, account, calendar, today)
                    if not days:
                        break
                    day = days[0]
                    prior = calendar[calendar.index(day) - 1]
                    previous = conn.execute("SELECT payload FROM sessions WHERE day=?", (prior,)).fetchone()
                    portfolio = json.loads(previous[0]) if previous else paper.initial_portfolio()
                    frozen = conn.execute("SELECT payload FROM targets WHERE day=?", (day,)).fetchone()
                    target = json.loads(frozen[0]) if frozen else None
                    if target and target["account"] != account:
                        raise ValueError(f"Target account does not match {account}")
                    state = paper.settle(config, portfolio, accepted_market(root, prior), accepted_market(root, day),
                                         target, calendar)
                    conn.execute("INSERT INTO sessions VALUES (?,?)", (day, paper.encode(state)))
                print(paper.encode({"account": account, "reconciled_session": day, "state": state}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--observe", action="store_true")
    args = parser.parse_args()
    if os.environ.get("LIVE_TRADING_ENABLED") != "false" or not args.root.resolve().is_relative_to(paper.ROOT):
        raise ValueError("Independent PAPER root with live trading explicitly disabled required")
    calendar = paper.checked_calendar()
    today = datetime.now(paper.SH).date().isoformat()
    if args.observe:
        dates = observe(args.root, calendar, today)
        print(paper.encode({"past_sessions_awaiting_reconciliation": dates}), flush=True)
    else:
        settle(args.root, calendar, today)
