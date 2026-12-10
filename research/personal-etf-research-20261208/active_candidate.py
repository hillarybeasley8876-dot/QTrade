"""Targeted cost and exposure checks for the previously selected E06 defense allocation."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from etf_replay import BASELINES, TRADITIONAL, Book, Market, execute, score_matrix, signals


def experiment(data, calendar, first, last, output, native):
    market = Market(data, calendar, first, last)
    ingredients = signals(market)
    base = next(rule for rule in TRADITIONAL if rule.name == "E06")
    baselines = [rule for rule in BASELINES if rule.name in {"C02", "C03"}]
    rules = baselines + [
        replace(base, name=f"E06_B{budget}_SL{cost}", budget=budget / 100, slip_bp=cost)
        for budget in (45, 50, 60) for cost in (5, 10, 15)
    ]
    scores = {rule.name: score_matrix(ingredients, rule) for rule in rules}
    if native:
        from native_etf import NativeBook

        class HistoricalHaltValueBook(NativeBook):
            def fill(self, day, symbol, quantity, price, side, signal):
                known_halt = "sz159915"
                if day == "2021-02-08" and known_halt in self.holdings:
                    market_data = self.market.trades[known_halt][day]
                    if np.isnan(market_data["open"]) and not market_data["tradable"]:
                        # Mark the suspended existing position for the risk calculation.
                        # Its executable quote remains absent and can never pass terms().
                        market_data["open"] = self.market.marks[known_halt][day]
                        try:
                            return super().fill(day, symbol, quantity, price, side, signal)
                        finally:
                            market_data["open"] = float("nan")
                return super().fill(day, symbol, quantity, price, side, signal)

        book = HistoricalHaltValueBook
    else:
        book = Book
    rows = execute(market, "E06:" + first + "/" + last, rules, scores, output, book_class=book)
    pd.DataFrame(rows).to_csv(output / "experiment_summary.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "calendar", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("first")
    cli.add_argument("last")
    cli.add_argument("--native", action="store_true")
    args = cli.parse_args()
    experiment(args.data, args.calendar, args.first, args.last, args.output, args.native)
