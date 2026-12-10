"""Check a native historical candidate against the original M4 replay."""

import argparse
import csv
from decimal import Decimal
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fmt(value):
    return str(value) if value is not None else None


def assess(reference, candidate, attribution):
    baseline_file = reference / "p3_daily.csv"
    daily_file = candidate / "p3_daily.csv"
    metrics_file = candidate / "p3_metrics.csv"
    original = read_csv(baseline_file)
    daily = read_csv(daily_file)
    metrics, = read_csv(metrics_file)
    sessions = [row["session"] for row in original]
    if len(sessions) != 440 or sessions != [row["session"] for row in daily]:
        raise ValueError("Expected 440 completed sessions matching the archived reference")
    initial = Decimal("30000")
    baseline = Decimal(original[-1]["nav_cny"]) - initial
    if baseline != Decimal("1501.3145"):
        raise ValueError("Unexpected frozen M4 baseline terminal value")
    peak = initial
    max_drawdown = Decimal()
    for row in daily:
        value = Decimal(row["nav_cny"])
        peak = max(peak, value)
        max_drawdown = max(max_drawdown, 1 - value / peak)
    gain = Decimal(daily[-1]["nav_cny"]) - initial
    assert abs(gain - Decimal(metrics["net_profit_cny"])) <= Decimal("0.0001")
    fees = sum(Decimal(row["transaction_fees_cny"]) for row in daily)
    assert fees == Decimal(metrics["transaction_fees_cny"])
    reasons = []
    if gain <= 0:
        reasons.append("NET_PROFIT_NONPOSITIVE")
    if gain <= baseline:
        reasons.append("NET_PROFIT_NOT_ABOVE_M4")
    if max_drawdown > Decimal("0.10"):
        reasons.append("DRAWDOWN_ABOVE_10_PERCENT")
    concentration = None
    if attribution:
        data = json.loads(attribution.read_text(encoding="utf-8-sig"))
        concentration = next(
            (Decimal(str(value["whole_net_less_etf_after_best_pre_dividend_entry_removed_cny"]))
             for value in data.values() if isinstance(value, dict)
             and value.get("whole_net_less_etf_after_best_pre_dividend_entry_removed_cny") is not None),
            None,
        )
    if concentration is not None and concentration <= 0:
        reasons.append("NO_MATCHED_ETF_ADVANTAGE_WITHOUT_BEST_ENTRY")
    boundary = max(i for i, day in enumerate(sessions) if day.startswith("2025"))
    return {
        "state": "REJECTED" if reasons else ("HISTORICALLY_ADMITTED" if concentration is not None else "AWAITING_ATTRIBUTION"),
        "reasons": reasons,
        "sessions": 440,
        "final_nav_cny": fmt(gain + initial),
        "net_profit_cny": fmt(gain),
        "net_diff_to_m4_cny": fmt(gain - baseline),
        "maximum_drawdown": fmt(max_drawdown),
        "fees_cny": fmt(fees),
        "fills": int(metrics["fills"]),
        "cash_closes": int(metrics["all_cash_closes"]),
        "mean_stock_fraction": fmt(mean(Decimal(row["stock_exposure_fraction"]) for row in daily)),
        "pnl_2025_cny": fmt(Decimal(daily[boundary]["nav_cny"]) - initial),
        "pnl_2026_cny": fmt(gain + initial - Decimal(daily[boundary]["nav_cny"])),
        "matched_etf_after_best_entry_cny": fmt(concentration),
        "input_sha256": {str(path): sha(path) for path in
                         (baseline_file, daily_file, metrics_file, *((attribution,) if attribution else ()))},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--attribution", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.reference, args.candidate, args.attribution), indent=2))
