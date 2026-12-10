"""Read completed native cadence metrics against the same-action 10-session arm."""

from argparse import ArgumentParser
from collections import Counter
from decimal import Decimal
from hashlib import file_digest
import json
from pathlib import Path


def load(path, pins):
    with path.open("rb") as stream:
        pins[str(path)] = file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        return json.load(stream)


def read_cadence(root, pins):
    acceptance = load(root / "acceptance.json", pins)
    if acceptance["state"] != "COMPLETED":
        raise ValueError("Cadence review requires an accepted full native account")
    lane = acceptance["policies"]["S1"]
    legs = {}
    for filename in ("contract.json", "decisions.json", "execution-orders.json", "p3-summary.json"):
        path = root / "S1" / filename
        legs[filename] = load(path, pins)
        if pins[str(path)] != lane["recorder"]["artifact_sha256"][filename]:
            raise ValueError(f"Cadence Recorder digest differs: {path}")
    summary = legs["p3-summary.json"]
    contract = legs["contract.json"]
    decisions = legs["decisions.json"]["decisions"]
    orders = legs["execution-orders.json"]["orders"]
    interval = contract["rebalance_sessions"]
    if summary != lane["summary"] or len(decisions) != summary["completed_closes"] or len(decisions) != 440:
        raise ValueError("Cadence ledger session/acceptance drift")
    if any(row["rebalance"] != (i % interval == 0) for i, row in enumerate(decisions)):
        raise ValueError("Cadence dates do not match the registered trading-session clock")
    if (contract["topk"], contract["normal_min_holding_sessions"], contract["normal_max_holding_sessions"]) != (3, 5, 20):
        raise ValueError("Cadence changed three-slot or original holding-age rules")
    exits = Counter()
    directions = Counter()
    filled_sells_per_session = Counter()
    for row in orders:
        bought = row["direction"] == 1
        if row["raw_shares"] > 0:
            directions["buy" if bought else "sell"] += 1
            if not bought:
                filled_sells_per_session[row["session"]] += 1
        if not bought and row["requested_raw_shares"] > row["raw_shares"]:
            exits[row["exit_reason"] or "UNCLASSIFIED"] += 1
    if sum(directions.values()) != summary["fills"] or max(filled_sells_per_session.values(), default=0) > 3:
        raise ValueError("Cadence trade counts or rotation cap disagree")
    return {
        **{key: summary[key] for key in (
            "first_session", "last_session", "completed_closes", "net_profit_cny", "maximum_drawdown",
            "mean_stock_exposure", "all_cash_closes", "turnover_notional_cny", "transaction_fees_cny",
            "closed_fifo_batches", "right_censored_fifo_batches", "share_weighted_closed_holding_sessions",
            "first_risk_observations", "risk_halted_sessions" )},
        "scheduled_check_every_sessions": interval,
        "scheduled_check_dates": sum(row["rebalance"] for row in decisions),
        "filled_buys": directions["buy"], "filled_sells": directions["sell"],
        "sell_attempts_with_unfilled_quantity_by_reason": exits,
        "maximum_same_session_filled_sells": max(filled_sells_per_session.values(), default=0),
    }


def compare(reference_root, candidate_root):
    pins = {}
    reference = read_cadence(reference_root, pins)
    candidate = read_cadence(candidate_root, pins)
    for field in ("first_session", "last_session", "completed_closes"):
        if reference[field] != candidate[field]:
            raise ValueError(f"Cadence window diverged: {field}")
    if reference["scheduled_check_every_sessions"] != 10:
        raise ValueError("Expected a 10-session reference")
    pnl = Decimal(candidate["net_profit_cny"]) - Decimal(reference["net_profit_cny"])
    extra_batches = candidate["closed_fifo_batches"] - reference["closed_fifo_batches"]
    return {
        "reference": reference, "candidate": candidate,
        "net_delta_to_ten_session_cny": str(pnl),
        "extra_buy_fills": candidate["filled_buys"] - reference["filled_buys"],
        "extra_sell_fills": candidate["filled_sells"] - reference["filled_sells"],
        "extra_closed_fifo_batches": extra_batches,
        "net_delta_per_extra_closed_fifo_batch_cny": str(pnl / extra_batches) if extra_batches > 0 else None,
        "input_sha256": pins,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2))
