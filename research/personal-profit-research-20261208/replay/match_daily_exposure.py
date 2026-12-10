"""Passive ETF mark-to-market diagnostic at known prior-close stock exposure."""

import argparse
import csv
from decimal import Decimal
from hashlib import file_digest
import json
from pathlib import Path

import pandas as pd


ETF_FULL_SHA = "ec96d3ba8ae1600d8345e3e7f88ea458a2a51dd30966461981e09cdd12065b9d"
ETF_OPEN_SHA = "96452fc881faf592af9d47b94f6afe0694b3242b9de1fd54f11bd234255a3db3"
INITIAL = Decimal("30000")


def pin(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def calculate(candidate, etf_full, etf_open):
    full_sha, open_sha = pin(etf_full), pin(etf_open)
    if full_sha != ETF_FULL_SHA or open_sha != ETF_OPEN_SHA:
        raise ValueError("Frozen ETF inputs changed")
    daily_path = candidate / "p3_daily.csv"
    with daily_path.open(encoding="utf-8-sig", newline="") as stream:
        daily = list(csv.DictReader(stream))
    sessions = [row["session"] for row in daily]
    if len(sessions) != 440 or sorted(set(sessions)) != sessions:
        raise ValueError("Expected the frozen 440-session daily ledger")
    original = pd.read_parquet(etf_full).set_index("date")
    opened = pd.read_parquet(etf_open)["open"]
    opened.index = opened.index.strftime("%Y-%m-%d")
    if not original.index.is_unique or not original.index.is_monotonic_increasing:
        raise ValueError("ETF archive dates cannot be tied to the execution calendar")
    first, last = (original.index.get_loc(sessions[i]) for i in (0, -1))
    benchmark = original.iloc[first - 1 : last + 1]
    if first == 0 or benchmark.index[1:].tolist() != sessions:
        raise ValueError("The ETF archive does not contain the same unbroken session axis")
    if not (benchmark["raw_valid"] & benchmark["adjustment_valid"]).all():
        raise ValueError("The ETF archive contains an invalid observation")
    if not benchmark["hfq_open"].eq(opened.loc[benchmark.index]).all():
        raise ValueError("Full ETF archive and approved ETF opening series disagree")
    if not benchmark["instrument"].eq("sh.510300").all():
        raise ValueError("The ETF archive instrument changed")

    benchmark_nav, prior_weight = INITIAL, Decimal(0)
    prev_close = Decimal(str(benchmark.iloc[0]["hfq_close"]))
    rows = []
    for row, (_, etf) in zip(daily, benchmark.iloc[1:].iterrows(), strict=True):
        close = Decimal(str(etf["hfq_close"]))
        if not (close.is_finite() and close > 0):
            raise ValueError("ETF total-return mark is unknown")
        return_fraction = close / prev_close - 1
        benchmark_nav *= 1 + prior_weight * return_fraction
        next_weight = Decimal(row["stock_exposure_fraction"])
        if not (Decimal(0) <= next_weight <= Decimal(1)):
            raise ValueError("Unexpected stock-exposure fraction in daily ledger")
        rows.append({"session": row["session"], "native_prior_close_exposure": prior_weight,
                     "etf_hfq_close_return": return_fraction, "benchmark_nav_cny": benchmark_nav,
                     "native_nav_cny": Decimal(row["nav_cny"])})
        prior_weight, prev_close = next_weight, close

    end_2025 = next(row for row in reversed(rows) if row["session"].startswith("2025-"))
    last_row = rows[-1]
    result = {
        "basis": "PREVIOUS_NATIVE_CLOSE_STOCK_EXPOSURE_TIMES_SAME_SESSION_SH510300_HFQ_CLOSE_RETURN",
        "sessions": len(rows), "first": sessions[0], "last": sessions[-1],
        "initial_cash_cny": INITIAL,
        "passive_terminal_nav_cny": benchmark_nav,
        "passive_2025_pnl_cny": end_2025["benchmark_nav_cny"] - INITIAL,
        "passive_2026_pnl_cny": benchmark_nav - end_2025["benchmark_nav_cny"],
        "native_terminal_nav_less_passive_cny": last_row["native_nav_cny"] - benchmark_nav,
        "inputs_sha256": {str(path): digest for path, digest in
                          ((daily_path, pin(daily_path)), (etf_full, full_sha), (etf_open, open_sha))},
        "diagnostic": "COST_FREE_MARK_TO_MARKET_WITH_FROZEN_NATIVE_PREVIOUS_EXPOSURE",
    }
    return result, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("etf_full", type=Path)
    parser.add_argument("etf_open", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report, day_rows = calculate(args.candidate, args.etf_full, args.etf_open)
    args.output.mkdir(exist_ok=False)
    with (args.output / "daily.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=day_rows[0].keys())
        writer.writeheader()
        writer.writerows(day_rows)
    with (args.output / "result.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, default=str, indent=2)
        stream.write("\n")
