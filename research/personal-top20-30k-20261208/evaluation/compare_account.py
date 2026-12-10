"""Compare a settled daily account with 510300, using lagged exposure and raw lots."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from hashlib import file_digest
from pathlib import Path


D = Decimal
ZERO = D(0)
CENT = D("0.01")
ETF_DIVIDENDS = (
    ("2025-06-18", "2025-06-27", D("0.088")),
    ("2026-01-19", "2026-01-27", D("0.123")),
)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value, minimum=ZERO, maximum=None):
    parsed = D(str(value))
    if not parsed.is_finite() or parsed < minimum or (maximum is not None and parsed > maximum):
        raise ValueError(f"Out-of-range numeric input: {value}")
    return parsed


def dates(rows, field):
    axis = [date.fromisoformat(row[field]).isoformat() for row in rows]
    if not axis or axis != sorted(set(axis)):
        raise ValueError(f"Missing, invalid or unordered dates in {field}")
    return axis


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def etf_commission(notional):
    return max(D("5"), notional * D("0.0005")).quantize(CENT, rounding=ROUND_HALF_UP)


def whole_lot(value, price):
    return int(value / (price * 100)) * 100


@dataclass
class EtfBook:
    cash: D
    nav: D
    units: int = 0
    receivable: D = ZERO
    fees: D = ZERO
    turnover: D = ZERO

    def settle(self, day, weight, prior_close, opening, closing, volume_cap=None):
        for ex_day, pay_day, per_unit in ETF_DIVIDENDS:
            if day == ex_day:
                self.receivable += self.units * per_unit
            if day == pay_day:
                self.cash += self.receivable
                self.receivable = ZERO

        target_units = whole_lot(self.nav * weight, prior_close)
        change = target_units - self.units
        if volume_cap is not None:
            change = min(max(change, -volume_cap), volume_cap)
        if change > 0:
            change = min(change, whole_lot(self.cash, opening))
            while change > 0 and change * opening + etf_commission(change * opening) > self.cash:
                change -= 100
        fee = etf_commission(abs(change) * opening) if change else ZERO
        self.cash -= change * opening + fee
        self.units += change
        self.fees += fee
        self.turnover += abs(change) * opening
        self.nav = self.cash + self.receivable + self.units * closing
        if self.cash < 0 or self.units < 0:
            raise ValueError(f"Invalid ETF risk balance on {day}")
        return change, fee


def evaluate(daily, etf, initial):
    sessions = dates(daily, "session")
    axis = dates(etf, "date")
    start = axis.index(sessions[0])
    if start == 0 or axis[start : start + len(sessions)] != sessions:
        raise ValueError("Require the same session axis and the immediately preceding ETF close")

    matched = EtfBook(initial, initial)
    full = EtfBook(initial, initial)
    prior_close = number(etf[start - 1]["raw_close"], D("0.001"))
    weight, last_nav, last_matched, peak, drawdown = ZERO, initial, initial, initial, ZERO
    day_rows = []
    for i, (row, quote) in enumerate(zip(daily, etf[start : start + len(sessions)], strict=True)):
        day = row["session"]
        opening = number(quote["raw_open"], D("0.001"))
        closing = number(quote["raw_close"], D("0.001"))
        prior_volume = etf[start + i - 1].get("raw_volume", "")
        cap = whole_lot(number(prior_volume) / 100, D(1)) if prior_volume else None
        matched_change, fee = matched.settle(day, weight, prior_close, opening, closing, cap)
        # Match the P1 initial budget convention, then retain the first allotment.
        full.settle(day, D(1) if i == 0 else ZERO, prior_close * D("1.10"), opening, closing,
                    cap if i == 0 else 0)
        nav = number(row["nav_cny"], D("0.01"))
        peak = max(peak, nav)
        drawdown = max(drawdown, 1 - nav / peak)
        excess = (nav - last_nav) - (matched.nav - last_matched)
        day_rows.append({
            "session": day, "nav_cny": nav, "matched_etf_nav_cny": matched.nav,
            "full_etf_nav_cny": full.nav, "daily_excess_cny": excess,
            "prior_stock_exposure_fraction": weight, "matched_etf_unit_change": matched_change,
            "matched_etf_units": matched.units, "matched_etf_fee_cny": fee,
            "matched_etf_cash_cny": matched.cash, "matched_etf_receivable_cny": matched.receivable,
        })
        prior_close, last_nav, last_matched = closing, nav, matched.nav
        weight = number(row["stock_exposure_fraction"], maximum=D(1))

    best = max(day_rows, key=lambda row: row["daily_excess_cny"])
    excess = last_nav - matched.nav
    blocks = []
    for i in range(0, len(day_rows), 20):
        subset = day_rows[i : i + 20]
        blocks.append({
            "first": subset[0]["session"], "last": subset[-1]["session"],
            "sessions": len(subset),
            "excess_cny": sum(row["daily_excess_cny"] for row in subset),
        })
    complete = [block for block in blocks if block["sessions"] == 20]
    positive_count = sum(block["excess_cny"] > ZERO for block in complete)
    gate = {
        "positive_net_profit": last_nav > initial,
        "positive_matched_excess": excess > ZERO,
        "positive_without_best_day": excess - best["daily_excess_cny"] > ZERO,
        "positive_in_majority_of_full_blocks": len(complete) >= 2 and positive_count * 2 > len(complete),
        "within_max_drawdown": drawdown <= D("0.10"),
    }
    return {
        "sessions": len(sessions), "first": sessions[0], "last": sessions[-1],
        "initial_cny": initial, "net_profit_cny": last_nav - initial,
        "matched_etf_pnl_cny": matched.nav - initial,
        "full_etf_pnl_cny": full.nav - initial,
        "matched_etf_fees_cny": matched.fees, "full_etf_fees_cny": full.fees,
        "matched_etf_turnover_cny": matched.turnover, "full_etf_turnover_cny": full.turnover,
        "max_drawdown": drawdown, "matched_excess_cny": excess,
        "best_excess_session": best["session"],
        "best_single_day_excess_cny": best["daily_excess_cny"],
        "excess_without_best_day_cny": excess - best["daily_excess_cny"],
        "full_blocks_positive": positive_count, "blocks": blocks,
        "economic_gates": gate, "economic_path_passed": all(gate.values()),
    }, day_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("daily", type=Path)
    parser.add_argument("etf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capital", type=D, default=D("30000"))
    args = parser.parse_args()
    report, rows = evaluate(read_rows(args.daily), read_rows(args.etf), number(args.capital, CENT))
    report["inputs_sha256"] = {str(path): digest(path) for path in (args.daily, args.etf)}
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "daily.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, default=str, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
