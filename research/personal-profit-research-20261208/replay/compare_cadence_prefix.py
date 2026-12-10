"""Compare a frozen daily ledger prefix against a same-policy native rerun."""

from argparse import ArgumentParser
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from pathlib import Path

from qtrade.research.personal_execution_attribution import account_bridge


EPSILON = Decimal("0.000001")


def read_json(path, pins):
    data = path.read_bytes()
    pins[str(path)] = sha256(data).hexdigest()
    return json.loads(data)


def money_matches(left, right):
    return abs(Decimal(str(left)) - Decimal(str(right))) <= EPSILON


def compare_rows(old, new, label):
    if len(old) != len(new):
        raise ValueError(f"Confirmed prefix {label} row counts differ: {len(old)} / {len(new)}")
    for previous, replayed in zip(old, new, strict=True):
        if previous != replayed:
            raise ValueError(f"Confirmed prefix {label} differs for {previous['session']}")


def read_confirmed_rows(root, count, pins):
    native = root / "S1"
    request = read_json(root / "request.json", pins)
    if (native / "settlement-transitions.json").is_file():
        raise ValueError("Expected the registered cash-action-only comparison")
    prefix = read_json(native / "completed-close-prefix.json", pins)
    if prefix["native_completed_closes_only"] is not True:
        raise ValueError("Expected the original native confirmed-close export")
    positions = prefix["positions"][:count]
    expected = request["execution_sessions"][:len(positions)]
    if [row["session"] for row in positions] != expected:
        raise ValueError("Native position rows do not follow the registered session axis")
    allowed = set(expected)
    task = {
        "positions": positions,
        "orders": [row for row in read_json(native / "execution-orders.json", pins)["orders"]
                   if row["session"] in allowed],
        "action_transitions": [row for row in read_json(native / "action-transitions.json", pins)["transitions"]
                               if row["session"] in allowed],
        "risk_observations": read_json(native / "risk.json", pins)["observations"][:len(positions)],
        "raw_share_mappings": read_json(native / "raw-share-mapping.json", pins)["sessions"][:len(positions)],
    }
    initial = Decimal(read_json(native / "contract.json", pins)["initial_cash_cny"])
    order_by_day = defaultdict(list)
    for row in task["orders"]:
        order_by_day[row["session"]].append(row)
    previous = {"cash": initial, "market_value": Decimal(0), "receivables": Decimal(0), "nav": initial}
    reconstructed = []
    for snapshot, transition in zip(positions, task["action_transitions"], strict=True):
        day = snapshot["session"]
        if transition["session"] != day:
            raise ValueError("Native action transition differs from confirmed position date")
        credited = Decimal(str(transition["cash_after_cny"])) - previous["cash"]
        cents = credited.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if cents < 0 or not money_matches(credited, cents):
            raise ValueError(f"Observed action opening cash cannot reconcile to a dividend on {day}")
        row = account_bridge(previous, snapshot, {"cash_credit_cny": cents, "settlement_cash_credit_cny": 0},
                             order_by_day[day])
        reconstructed.append({"session": day, **row})
        previous = {"cash": row["cash_end"], "market_value": row["market_value_end"],
                    "receivables": row["receivables_end"], "nav": row["nav_end"]}
    task["financial_rows"] = reconstructed
    native_accounting = native / "accounting.json"
    if native_accounting.is_file():
        booked = read_json(native_accounting, pins)["daily"][:len(positions)]
        mapping = {"cash_credit_cny": "cash_dividend_credit", "cash": "cash_end", "stock_value": "market_value_end",
                   "nav": "nav_end", "fees": "total_fee", "settlement_cash_credit_cny": "cash_settlement_credit"}
        for native_row, replayed in zip(booked, reconstructed, strict=True):
            if native_row["session"] != replayed["session"] or not all(
                money_matches(native_row[key], replayed[value]) for key, value in mapping.items()
            ):
                raise ValueError(f"Native full accounting disagrees with its confirmed prefix on {native_row['session']}")
    return request, task


def compare(previous, replayed, expected_closes=99, expected_last="2025-06-04"):
    if expected_closes < 1:
        raise ValueError("Expected at least one confirmed close")
    pins = {}
    older_request, older = read_confirmed_rows(previous, expected_closes, pins)
    newer_request, newer = read_confirmed_rows(replayed, expected_closes, pins)
    changed = {key for key in older_request.keys() | newer_request.keys()
               if older_request.get(key) != newer_request.get(key)}
    allowed = {"corporate_actions", "source_cache_max_symbols", "profit_research_20261208"}
    if changed - allowed:
        raise ValueError(f"Fixed decision inputs drifted: {sorted(changed - allowed)}")
    if len(older["positions"]) != expected_closes or older["positions"][-1]["session"] != expected_last:
        raise ValueError(f"Reference must contain {expected_closes} confirmed closes through {expected_last}")
    for label, rows in older.items():
        compare_rows(rows, newer[label], label)
    finance = older["financial_rows"]
    return {
        "state": "CONFIRMED_PREFIX_MATCHED",
        "first_session": finance[0]["session"], "last_session": finance[-1]["session"],
        "compared_rows": {key: len(value) for key, value in older.items()},
        "reference_source_cache_max_symbols": older_request.get("source_cache_max_symbols", 128),
        "replay_source_cache_max_symbols": newer_request.get("source_cache_max_symbols", 128),
        "changed_request_fields": sorted(changed),
        "dividend_cash_cny": sum(row["cash_dividend_credit"] for row in finance),
        "fees_cny": sum(row["total_fee"] for row in finance),
        "terminal_cash_cny": finance[-1]["cash_end"], "terminal_nav_cny": finance[-1]["nav_end"],
        "financial_rows_basis": "CONFIRMED_POSITIONS_PLUS_OBSERVED_OPEN_ACTION_CASH_AND_NATIVE_ORDERS",
        "input_sha256": pins,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("replayed", type=Path)
    parser.add_argument("--expected-closes", type=int, default=99)
    parser.add_argument("--expected-last", default="2025-06-04")
    args = parser.parse_args()
    print(json.dumps(compare(args.previous, args.replayed, args.expected_closes, args.expected_last), default=str, indent=2))
