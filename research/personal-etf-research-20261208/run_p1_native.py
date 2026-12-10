"""Run isolated stock-state pairs over the already validated four-seat PAPER research adapter."""

import argparse
from dataclasses import replace
from decimal import Decimal as D
import json
import os
from pathlib import Path
import sys


MOUNT = Path(os.environ.get("QTRADE_DATA_ROOT", Path.home() / "QTrade-data"))
RESEARCH = MOUNT / "personal-etf-research-20261208"
OLD = Path(__file__).resolve().parents[1] / "personal-top20-30k-20261208/replay"
sys.path.insert(0, str(OLD))

import four_seat
import run_replay


def run(scores, start, end, out, cadence, hold, dividends=None):
    if os.environ.get("LIVE_TRADING_ENABLED") != "false" or not out.resolve().is_relative_to(RESEARCH):
        raise ValueError("Only isolated PAPER research is permitted")
    quotes_type = run_replay.HistoricQuotes
    if dividends:
        from p1_cash_dividends import replay_with_dividends
        quotes_type, run_replay.FourSeatBook = replay_with_dividends(dividends)
    quotes = quotes_type(run_replay.FORMAL, run_replay.PAPER, run_replay.SNAPSHOTS)
    days = quotes.calendar[quotes.offsets[start]:quotes.offsets[end] + 1]
    ranked = run_replay.score_groups(scores)
    for row in ranked.values():
        if row["sources"] == ["known_gate_closed"]:
            row["ranks"] = ()
    original_freeze = run_replay.freeze_review
    four_seat.MAX_CONCENTRATION = D(".20")

    def freeze(book, *args, **kwargs):
        fixed = original_freeze(book, *args, **kwargs)
        previous = args[4] or {}
        if hold == 5 or not fixed.candidates:
            return fixed
        ranks = {row.symbol: row.rank for row in fixed.candidates}
        exits = [
            (symbol, int(qty), ranks.get(symbol, 21), previous["holding_age"][symbol])
            for symbol, qty in previous.get("holdings", {}).items()
            if previous["holding_age"][symbol] >= hold and ranks.get(symbol, 21) > 4
        ]
        return replace(fixed, exits=tuple(sorted(exits, key=lambda row: (-row[2], -row[3], row[0]))))

    run_replay.freeze_review = freeze
    out.mkdir(exist_ok=False, parents=True)
    report = run_replay.write_case("native-4", out, quotes, days, ranked, run_replay.file_hash(scores),
                                   cadence, D(".60"))
    if dividends:
        with (out / "native-4/events.jsonl").open(encoding="utf-8") as events:
            credits = [credit for line in events for credit in json.loads(line)["result"].get("dividend_credits", ())]
        run_replay.write_json(out / "dividend-credits.json", {"credits": credits, "tax_policy": "20% closing reserve",
                                                             "mode": "HISTORICAL_RESEARCH_ONLY"})
    run_replay.write_json(out / "paired-receipt.json", {
        "strategy": scores.stem, "review_interval": cadence, "minimum_holding": hold,
        "gross_target": ".60", "maximum_new_position": ".20", "inputs_sha256": run_replay.file_hash(scores),
        "result": report, "sources": quotes.sources, "broker_orders_enabled": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("start")
    parser.add_argument("end")
    parser.add_argument("out", type=Path)
    parser.add_argument("cadence", type=int, choices=(3, 5))
    parser.add_argument("hold", type=int, choices=(3, 5))
    parser.add_argument("--dividends", type=Path)
    args = parser.parse_args()
    run(args.scores, args.start, args.end, args.out, args.cadence, args.hold, args.dividends)
