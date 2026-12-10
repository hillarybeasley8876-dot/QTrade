"""Test a ten-year bond sleeve and ordering the affordability filter before ETF selection."""

import argparse
from dataclasses import replace
from decimal import Decimal as D, ROUND_HALF_UP
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil

import pandas as pd

import etf_replay as replay


BOND = "sh511260"
PAYMENTS = {
    "2025-09-23": ("2025-09-22", "2025-09-26", "1.36",
                    "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2025-09-18/511260_20250918_HDYX.pdf"),
    "2025-12-26": ("2025-12-25", "2025-12-31", "0.833",
                    "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2025-12-23/511260_20251223_ZED8.pdf"),
    "2026-03-25": ("2026-03-24", "2026-03-30", "0.6711",
                    "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-03-20/511260_20260320_QYES.pdf"),
    "2026-06-25": ("2026-06-24", "2026-06-30", "1.2686",
                    "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-06-22/511260_20260622_BWI3.pdf"),
    "2026-09-18": ("2026-09-17", "2026-09-23", "1.2747", "https://www.sohu.com/a/1076172627_122121789"),
}
WINDOWS = (("2020-01-02", "2022-12-30"), ("2023-07-03", "2024-12-31"),
           ("2025-01-02", "2026-12-07"), ("2020-01-02", "2026-12-07"))
ORIGINAL_CHOOSE = replay.choose


def reconcile_payments(original, destination, calendar):
    payload = (original / "coverage.json").read_bytes()
    manifest = json.loads(payload)
    listing = next(row for row in manifest["funds"] if row["symbol"] == BOND)
    bars = pd.read_parquet(original / f"{BOND}.parquet")
    offsets = {session: index for index, session in enumerate(json.loads(calendar.read_bytes()))}
    if set(listing["unconfirmed_pay_sessions"]) != set(PAYMENTS) or listing["split_sessions"]:
        raise ValueError("Unexpected change in 10-year bond entitlement scope")
    for event in listing["cash_events"]:
        ex = event["ex"]
        record, pay, amount, source = PAYMENTS[ex]
        if (event["pay"] is not None or record != event["record"] or D(amount) != D(str(event["cash_per_unit"]))
                or not {record, ex, pay}.issubset(bars.index) or offsets[record] + 1 != offsets[ex]
                or offsets[pay] < offsets[ex]):
            raise ValueError(f"Inconsistent exchange dividend terms for {BOND}/{ex}")
        event.update(pay=pay, source=source)
    listing["unconfirmed_pay_sessions"] = []
    manifest["bond_dividend_evidence"] = {
        "parent_coverage_sha256": sha256(payload).hexdigest(), "first_comparison_start": WINDOWS[0][0],
        "unrepaired_early_raw_session": "2018-08-17", "cash_dates": "EXCHANGE_LISTED_UNITS",
        "evidence": "Four SSE issuer notices read by web; September 2026 issuer terms reproduced by two sources",
        "last_distribution_cash_date_cross_check": "https://fund.stockstar.com/funds/f10/fundfh_511260.html",
    }
    destination.mkdir(exist_ok=False)
    for parquet in original.glob("*.parquet"):
        shutil.copy2(parquet, destination / parquet.name)
    (destination / "coverage.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")


def choose(rules, market, scores, day_index, book):
    if rules.name.startswith("C07_10Y"):
        day = market.days[day_index]
        weights = {"sh510300": .15, BOND: .50, "sh518880": .05}
        return {symbol: weight for symbol, weight in weights.items() if market.eligible.at[day, symbol]}
    if rules.name == "E06_B50_AFFORDABLE":
        day = market.days[day_index]
        budget = book.nav * D(str(min(rules.cap, rules.budget / rules.slots)))
        slip = D(rules.slip_bp) / 10000
        candidates = scores.loc[day].where(market.eligible.loc[day]).dropna()
        masked = scores.copy()
        for symbol in candidates.index.difference(list(book.holdings)):
            plan = (replay.money(market.marks[symbol][day]) * (1 + slip)).quantize(
                replay.TICK, rounding=ROUND_HALF_UP)
            notional = plan * 100
            cost = replay.FEE.calculate(notional, 1, day)["total"]
            if notional + cost > budget:
                masked.at[day, symbol] = float("nan")
        return ORIGINAL_CHOOSE(rules, market, masked, day_index, book)
    return ORIGINAL_CHOOSE(rules, market, scores, day_index, book)


def compare(original, extended, calendar, out):
    active = next(rule for rule in replay.TRADITIONAL if rule.name == "E06")
    base = [rule for rule in replay.BASELINES if rule.name in {"C02", "C03", "C07"}]
    passive = next(rule for rule in base if rule.name == "C07")
    active = replace(active, name="E06_B50", budget=.50)
    replay.choose = choose
    try:
        for first, last in WINDOWS:
            for data in (original, extended):
                market = replay.Market(data, calendar, first, last)
                extra = [replace(passive, name="C07_10Y")] if data == extended else []
                rules = base + [active, replace(active, name="E06_B50_AFFORDABLE"), *extra]
                ingredients = replay.signals(market)
                scores = {rule.name: replay.score_matrix(ingredients, rule) for rule in rules}
                target = out / f"{first}_{last}_{data.name}"
                rows = replay.execute(market, first + "/" + last, rules, scores, target)
                summary = pd.DataFrame(rows)
                summary.to_csv(target / "experiment_summary.csv", index=False)
                print(first, last, data.name, summary[["strategy_id", "status", "net_profit_cny", "max_drawdown"]]
                      .to_string(index=False), flush=True)
    finally:
        replay.choose = ORIGINAL_CHOOSE


def compare_native(data, calendar, out):
    if os.environ.get("LIVE_TRADING_ENABLED") != "false":
        raise ValueError("Explicit PAPER-only environment required")
    from native_etf import NativeBook

    market = replay.Market(data, calendar, *WINDOWS[-1])
    ingredients = replay.signals(market)
    baseline = next(rule for rule in replay.BASELINES if rule.name == "C03")
    passive = next(rule for rule in replay.BASELINES if rule.name == "C07")
    rules = [baseline]
    for name in ("C07", "C07_10Y"):
        rules.extend(replace(passive, name=f"{name}_SL{cost}", slip_bp=cost, gate=True) for cost in (5, 10, 15))
    scores = {rule.name: replay.score_matrix(ingredients, rule) for rule in rules}
    replay.choose = choose
    try:
        rows = replay.execute(market, "/".join(WINDOWS[-1]), rules, scores, out, book_class=NativeBook)
    finally:
        replay.choose = ORIGINAL_CHOOSE
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "experiment_summary.csv", index=False)
    print(summary[["strategy_id", "status", "net_profit_cny", "max_drawdown", "fee_cny"]].to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "extended", "calendar", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--native", action="store_true")
    arguments = cli.parse_args()
    reconcile_payments(arguments.original, arguments.extended, arguments.calendar)
    if arguments.native:
        compare_native(arguments.extended, arguments.calendar, arguments.output)
    else:
        compare(arguments.original, arguments.extended, arguments.calendar, arguments.output)
