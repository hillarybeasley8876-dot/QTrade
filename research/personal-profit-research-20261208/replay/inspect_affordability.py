"""Read how the one-lot screen changed actual native buy and sell cohorts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def inspect(reference, candidate):
    input_pins = {}

    def read(root, name, key):
        path = root / "S1" / name
        raw = path.read_bytes()
        input_pins[str(path)] = sha256(raw).hexdigest()
        return json.loads(raw)[key]

    decision_lanes = [read(path, "decisions.json", "decisions") for path in (reference, candidate)]
    execution_lanes = [read(path, "execution-orders.json", "orders") for path in (reference, candidate)]
    sessions = [row["session"] for row in decision_lanes[0]]
    if len(sessions) != 440 or sessions != [row["session"] for row in decision_lanes[1]]:
        raise ValueError("Expected both original completed 440-session S1 axes")

    summaries = []
    lane_trades = []
    for orders in execution_lanes:
        by_day = defaultdict(list)
        by_year = defaultdict(list)
        for row in orders:
            if row["raw_shares"] > 0:
                by_day[row["session"]].append((row["direction"], row["instrument"], row["raw_shares"]))
                if row["direction"] == 1:
                    by_year[row["session"][:4]].append(Decimal(str(row["raw_reference_open"])))
        lane_trades.append(by_day)
        summaries.append({year: {"filled_buy_count": len(terms), "median_raw_entry_price_cny": str(median(terms))}
                          for year, terms in sorted(by_year.items())})

    screens = []
    attr_counts, limited = Counter(), Counter()
    for row in decision_lanes[1]:
        if "affordability_screen" not in row:
            continue
        before = set(row["score_selected_before_affordability"])
        after = set(row["score_selected_after_affordability"])
        evidence = row["affordability_screen"]
        attr_counts.update(item["state"] for item in evidence)
        for item in evidence:
            if item["state"] == "PRIOR_RAW_LOT_AND_FEES_UNAFFORDABLE":
                limited.update(item["limiting_caps"])
        screens.append({"session": row["session"], "added": sorted(after - before), "removed": sorted(before - after),
                        "observed_added_one_lot_raw_close_cny": {item["instrument"]: item.get("prior_raw_close_cny")
                                                               for item in evidence if item["instrument"] in after - before},
                        "filled_candidate_buys": [instrument for direction, instrument, _ in lane_trades[1][row["session"]]
                                                  if direction == 1]})

    changed_days = [day for day in sessions if sorted(lane_trades[0][day]) != sorted(lane_trades[1][day])]
    first_change = changed_days[0] if changed_days else None
    first_context = []
    for decisions, trades in zip(decision_lanes, lane_trades, strict=True):
        if first_change is None:
            break
        day_row = decisions[sessions.index(first_change)]
        first_context.append({
            key: day_row.get(key) for key in ("held_names", "orders", "prior_nav", "prior_cash", "target_entry_exposure",
                                              "score_selected_before_affordability", "score_selected_after_affordability")
        } | {"actual_fills": trades[first_change]})

    return {
        "execution_sessions": len(sessions), "review_sessions_with_screen": len(screens),
        "candidate_screen_states": attr_counts, "unaffordable_limiting_caps_including_ties": limited,
        "reviews_changed_membership": sum(bool(row["added"] or row["removed"]) for row in screens),
        "reviews_filled_at_least_one_added_name": sum(bool(set(row["added"]) & set(row["filled_candidate_buys"]))
                                                    for row in screens),
        "changed_execution_days_by_year": Counter(x[:4] for x in changed_days),
        "first_execution_difference_session": first_change,
        "first_execution_difference_baseline_and_candidate": first_context,
        "filled_buy_prices_baseline_and_candidate": summaries,
        "entries_per_review": screens,
        "input_sha256": input_pins,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.reference, args.candidate), indent=2))
