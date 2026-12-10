"""Read the frozen M4 decisions and reconciled cash bridge without opening a ledger."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def amount(row, name):
    return Decimal(row[name])


def indexed_excess(rows, horizon):
    by_date = defaultdict(list)
    for row in rows:
        gross = row[f"h{horizon}_gross"]
        etf = row[f"h{horizon}_etf"]
        if row[f"h{horizon}_status"] == "VALID" and gross and etf:
            by_date[row["session"]].append(float(gross) - float(etf))
    return {day: mean(group) for day, group in by_date.items()}


def event_returns(rows, horizon):
    """Compare equal-weight candidates within dates, then equal-weight the dates."""
    events = list(indexed_excess(rows, horizon).values())
    return {
        "matched_dates": len(events),
        "mean_gross_excess": mean(events) if events else None,
        "winning_dates": sum(value > 0 for value in events),
    }


def paired_returns(original, variant, horizon):
    base = indexed_excess(original, horizon)
    other = indexed_excess(variant, horizon)
    matching_days = sorted(base.keys() & other.keys())
    diff = [other[day] - base[day] for day in matching_days]
    return {
        "matched_dates": len(matching_days),
        "mean_excess_change": mean(diff) if diff else None,
        "improved_dates": sum(value > 0 for value in diff),
        "unchanged_dates": sum(value == 0 for value in diff),
    }


def score_views(day_rows):
    original = [row for row in day_rows if int(row["rank"]) <= 3]
    affordable = [row for row in day_rows if int(row["affordable_raw_shares"] or "0") >= 100]
    filled = [row for row in day_rows if int(row["native_filled_raw_shares"] or "0") > 0]
    return original, affordable, filled


def summarize(candidates, reviews, bridge):
    day_rows = defaultdict(list)
    for row in candidates:
        day_rows[row["session"]].append(row)
    for group in day_rows.values():
        group.sort(key=lambda row: int(row["rank"]))
        if [int(row["rank"]) for row in group] != list(range(1, 6)):
            raise ValueError("Archived top-five rank coverage mismatch")
    if len(reviews) != len(day_rows) or {r["session"] for r in reviews} != set(day_rows):
        raise ValueError("Archived review dates do not match candidates")
    calendar = [r["session"] for r in bridge]
    if len(calendar) != 440 or calendar != sorted(set(calendar)):
        raise ValueError("Expected the original 440 distinct M4 cash bridge rows")
    if any(amount(r, name) != 0 for r in bridge for name in ("cash_reconcile_diff", "nav_reconcile_diff")):
        raise ValueError("Cash or NAV reconciliation failure")
    if amount(bridge[0], "nav_begin") != 30_000 or amount(bridge[-1], "nav_end") != Decimal("31501.3145"):
        raise ValueError("Frozen M4 initial or terminal NAV mismatch")
    verified_days = {r["session"]: r for r in bridge}
    summaries = []
    returns_by_view = defaultdict(list)
    for review in reviews:
        session = review["session"]
        market_day = verified_days[session]
        rows = day_rows[session]
        eligible = review["risk_accepts_new"] == "True"
        if any((row["risk_accepts_new"] == "True") != eligible for row in rows):
            raise ValueError(f"Risk state mismatch for {session}")
        original, affordable, filled = score_views(rows)
        if eligible:
            for key, group in (("top3", original), ("affordable_from_top5", affordable[:3]), ("actual_fills", filled)):
                returns_by_view[key].extend(group)
        summaries.append({
            "session": session,
            "signal": review["signal"],
            "risk_accepts_new": eligible,
            "market_target": review["target"],
            "slot_budget_cny": review["slot_budget"],
            "gross_room_cny": review["gross_room"],
            "occupied_names": int(review["occupied_names"]),
            "top3": [r["instrument"] for r in original],
            "affordable_from_top5": [r["instrument"] for r in affordable[:3]],
            "actual_fills": [r["instrument"] for r in filled],
            "actual_fee_cny": market_day["total_fee"],
            "closing_cash_cny": market_day["cash_end"],
            "closing_nav_cny": market_day["nav_end"],
            "decisions": [{
                "rank": int(row["rank"]),
                "instrument": row["instrument"],
                "price_band_cny": row["price_band_cny"],
                "budget_cny": row["available_budget_cny"],
                "one_lot_cost_cny": row["one_lot_cost_cny"],
                "selection": row["selection"],
                "native_filled_shares": int(row["native_filled_raw_shares"] or "0"),
                "h5_gross": row["h5_gross"] or None,
                "h10_gross": row["h10_gross"] or None,
            } for row in rows],
        })
    return {
        "scope": "FROZEN_M4_ALLOCATION_DIAGNOSTIC_NO_NEW_ACCOUNT",
        "sessions": len(calendar),
        "review_sessions": len(reviews),
        "new_risk_review_sessions": sum(r["risk_accepts_new"] for r in summaries),
        "cash_only_closes": sum(amount(r, "market_value_end") == 0 for r in bridge),
        "mean_stock_fraction": float(mean(amount(r, "market_value_end") / amount(r, "nav_end") for r in bridge)),
        "archived_selection_counts": dict(Counter(row["selection"] for row in candidates)),
        "close_fees_cny": str(sum(amount(r, "total_fee") for r in bridge)),
        "risk_allowed_views": {
            key: {
                "rows": len(rows),
                "price_band_counts": dict(Counter(r["price_band_cny"] for r in rows)),
                "median_prior_share_price": median([float(r["prior_raw_close_cny"]) for r in rows if r["prior_raw_close_cny"]]),
                "h5": event_returns(rows, 5),
                "h10": event_returns(rows, 10),
            } for key, rows in returns_by_view.items()
        },
        "paired_against_top3": {
            key: {f"h{horizon}": paired_returns(returns_by_view["top3"], rows, horizon)
                  for horizon in (5, 10)}
            for key, rows in returns_by_view.items() if key != "top3"
        },
        "review_days": summaries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Directory with frozen review-candidates.csv and review-days.csv")
    parser.add_argument("cash_bridge", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sources = [args.archive / "review-candidates.csv", args.archive / "review-days.csv", args.cash_bridge]
    result = summarize(*(read_rows(path) for path in sources))
    result["input_sha256"] = {path.name: sha256(path.read_bytes()).hexdigest() for path in sources}
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
