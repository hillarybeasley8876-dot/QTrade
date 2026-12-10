"""Verify the 11/30 two-source market candidate against both frozen accounts."""

import argparse
import base64
import csv
from datetime import datetime
from decimal import Decimal as D
from io import StringIO
import json
from pathlib import Path
import shlex
import subprocess

from collect_tencent_quotes import BENCHMARK, parse_batch, sha256, write_json


PRICE_FIELDS = {"open": "open", "high": "high", "low": "low", "close": "close", "preclose": "pre_close"}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def csv_by_symbol(blob):
    rows = {}
    for row in csv.DictReader(StringIO(blob.decode("utf-8-sig"))):
        number, venue = row["symbol"].split(".")
        symbol = venue + number
        check(symbol not in rows, "duplicate CSV symbol: " + symbol)
        rows[symbol] = row
    return rows


def checked_csv(root, name, day):
    basename = f"{name}-{day.replace('-', '')}"
    blob = (root / f"{basename}.csv").read_bytes()
    receipt = json.loads((root / f"{basename}.json").read_bytes())
    check(sha256(blob) == receipt["sha256"], "Money Tree body hash mismatch: " + basename)
    rows = csv_by_symbol(blob)
    check(all(row["trade_date"] == day.replace("-", "") for row in rows.values()), "wrong CSV session: " + basename)
    return rows


def validated_snapshot(root, session, expected):
    blob = (root / "quote-candidate.json").read_bytes()
    snapshot = json.loads(blob)
    check(snapshot["session"] == session.date().isoformat(), "Tencent snapshot session mismatch")
    actual = {}
    for batch in snapshot["batches"]:
        raw = (root / batch["raw_file"]).read_bytes()
        check(sha256(raw) == batch["sha256"] and len(raw) == batch["size"], "Tencent batch hash mismatch")
        check(batch["http_status"] == 200 and "parser_error" not in batch, "Tencent request failed")
        check(not set(actual).intersection(batch["requested"]), "duplicate Tencent batch member")
        actual.update(parse_batch(raw, batch["requested"], session.date(), datetime.fromisoformat(batch["observed_at"]),
                                  batch["raw_file"], batch["sha256"]))
    check(set(actual) == expected and actual == snapshot["quotes"], "Tencent raw replay differs from candidate")
    return actual, snapshot["observed_at"], sha256(blob)


def market_inputs(root):
    evidence = root / "frozen"
    target_bytes = (evidence / "top20-target-2026-11-30.json").read_bytes()
    target = json.loads(target_bytes)
    intent = json.loads((evidence / "p4-intent-2026-11-30.json").read_bytes())
    opening = json.loads((evidence / "top20-previous-session.json").read_bytes())
    readback = json.loads((evidence / "native-readback.json").read_bytes())
    frozen_sql = readback["top_target_sql"]
    check(sha256(frozen_sql["payload"].encode()) == frozen_sql["id"] and json.loads(frozen_sql["payload"]) == target,
          "frozen Top20 bytes do not match its native target")
    execution = datetime.fromisoformat(target["execution_at"])
    day = execution.date().isoformat()
    prior_day = target["score_session"]
    check(opening["session"] == prior_day == intent["signal_session"] and intent["execution_session"] == day,
          "frozen native account dates disagree")
    holdings = opening["holdings"]
    p4_prior_doc = readback["p4_documents"]["settlement-" + prior_day]
    p4_settlement = json.loads(base64.b64decode(p4_prior_doc["body_b64"]))
    p4_positions = (evidence / "p4-previous-positions.json").read_bytes()
    check(sha256(p4_positions) == p4_settlement["native_file_pins"]["positions.json"] and
          p4_settlement["checkpoint_id"] == intent["prior_checkpoint_id"], "P4 prior holdings pin mismatch")
    p4_last = json.loads(p4_positions)["positions"][-1]
    check(p4_last["session"] == prior_day, "P4 prior holdings path date mismatch")
    p4_old = p4_last["holdings"]
    slots = intent["policy"]["slots"]
    p4_candidates = intent["ranked_eligible_instruments"][:slots]
    ranked = sorted((row for row in target["scores"] if row[0] not in holdings), key=lambda row: D(row[1]), reverse=True)
    check(len(holdings) == target["policy"]["topk"], "unexpected Top20 frozen holding count")
    n_drop = target["policy"]["n_drop"]
    check(D(ranked[n_drop - 1][1]) > D(ranked[n_drop][1]), "buy-candidate cutoff is tied")
    top_candidates = [pair[0] for pair in ranked[:n_drop]]
    required = set(holdings) | set(top_candidates) | set(p4_old) | set(p4_candidates)

    anchor = csv_by_symbol((root / "anchor-20261127.csv").read_bytes())
    check(all(row["date"] == prior_day for row in anchor.values()), "unexpected prior anchor dates")
    quotes, observed_at, tencent_pin = validated_snapshot(root / "tencent", execution, set(anchor))
    daily = checked_csv(root / "money-tree", "daily_kline", day)
    prior = checked_csv(root / "money-tree", "daily_kline", prior_day)
    factors = checked_csv(root / "money-tree", "adj_factor", day)
    prior_factors = checked_csv(root / "money-tree", "adj_factor", prior_day)
    trade = {symbol for symbol, row in quotes.items() if row["quote_state"] == "OBSERVED_TRADE"} - {BENCHMARK}
    check(trade == set(daily).intersection(quotes), "stock coverage differs between sources")
    check(required <= trade, "critical holding or frozen candidate missing from the candidate source")
    max_volume_gap = D(0)
    max_amount_gap = D(0)
    market = {}
    for symbol in sorted(trade):
        q, row, old = quotes[symbol], daily[symbol], anchor[symbol]
        check(all(D(q[key]) == D(row[col]) for key, col in PRICE_FIELDS.items()), "raw price mismatch: " + symbol)
        volume = D(row["vol"]) * 100
        check(volume > 0 and volume == volume.to_integral_value(), "invalid exact daily volume: " + symbol)
        volume_gap = abs(volume - D(q["volume_shares_rounded"]))
        amount_gap = abs(D(row["amount"]) * 1000 - D(q["amount_cny"]))
        check(volume_gap <= 50 and amount_gap <= D("0.5"), "outside Tencent unit precision: " + symbol)
        max_volume_gap, max_amount_gap = max(max_volume_gap, volume_gap), max(max_amount_gap, amount_gap)
        prior_volume = int(D(old["volume"])) if old["volume"] and D(old["volume"]).is_finite() else None
        factor_now = factors.get(symbol, {}).get("adj_factor")
        factor_old = prior_factors.get(symbol, {}).get("adj_factor")
        old_factor_ok = old["hfq_close"] and D(old["hfq_close"]).is_finite() and D(old["hfq_close"]) > 0
        clear = (
            D(old["close"]) == D(q["preclose"]) and D(factor_now) == D(factor_old)
            if prior_volume and old_factor_ok and factor_now and factor_old else None
        )
        market[symbol] = {
            "open": q["open"], "close": q["close"], "preclose": q["preclose"], "volume": int(volume),
            "prior_volume": prior_volume, "limit_up": q["limit_up"], "limit_down": q["limit_down"],
            "is_st": q["is_st"] == "1", "corporate_action_clear": clear,
        }
        if symbol in required:
            check(clear is True and q["is_st"] == "0" and q["limit_up"] and q["limit_down"],
                  "critical holding or candidate has unresolved admission: " + symbol)
            check(all(D(old[key]) == D(prior[symbol][col]) for key, col in PRICE_FIELDS.items()),
                  "critical holding or candidate prior raw price differs: " + symbol)
    etf = json.loads((root / "etf/etf-candidate.json").read_bytes())
    check(etf["session"] == day and etf["symbol"] == BENCHMARK and etf["tradestatus"] == "1" and
          etf["evidence"]["tencent_snapshot_sha256"] == tencent_pin, "ETF candidate mismatch")
    report = {
        "schema_version": "qtrade.paper-market-inputs-cross-check.v1", "session": day,
        "observed_at": max(observed_at, etf["observed_at"]), "tencent_sha256": tencent_pin,
        "top20_target_id": frozen_sql["id"], "top20_target_file_sha256": sha256(target_bytes),
        "top20_previous_holdings": holdings, "top20_ranked_unheld_candidates": top_candidates,
        "p4_intent_id": intent["intent_id"], "p4_previous_holdings": p4_old, "p4_ranked_entry_prefix": p4_candidates,
        "required_symbols": sorted(required | {BENCHMARK}),
        "required_stock_rows": {symbol: market[symbol] for symbol in sorted(required)},
        "stock_price_checks": len(PRICE_FIELDS) * len(trade), "observed_stocks": len(trade),
        "st_stocks": sum(market[symbol]["is_st"] for symbol in trade),
        "maximum_volume_gap_shares": str(max_volume_gap), "maximum_amount_gap_cny": str(max_amount_gap),
    }
    return report, market


NATIVE = r'''
from contextlib import closing
from datetime import UTC, date, datetime
from decimal import Decimal as D
from pathlib import Path
import json
import sqlite3
import sys
from qtrade.execution import FeeSchedule
from qtrade.research.daily_top20_paper import parse_target, session_time
from qtrade.research.forward_paper import ObservedSession, ObservedSecurity
from qtrade.research.topk_forward import decision

evidence = json.load(sys.stdin)
root, report = Path(evidence['root']), evidence['report']
session = report['session']
path = root / 'ledger-snapshots' / ('target-' + session) / 'forward.sqlite'
with closing(sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1', uri=True)) as db:
 db.execute('PRAGMA query_only=ON')
 data, = db.execute('SELECT payload FROM targets WHERE id=?',(report['top20_target_id'],)).fetchone()
 target = parse_target(json.loads(data))
 earlier = [json.loads(row[0]) for row in db.execute('SELECT result FROM sessions WHERE status=? ORDER BY day',('COMPLETE',))]
config = json.loads((root/'config.json').read_bytes())
index = config['calendar'].index(session)
previous, current, following = [date.fromisoformat(day) for day in config['calendar'][index-1:index+2]]
assert len(earlier) == 5 and earlier[-1]['session'] == previous.isoformat()
assert len(earlier[0]['fills']) == 20 and all(not row['fills'] for row in earlier[1:])
holdings = earlier[-1]['holdings']
assert holdings == report['top20_previous_holdings'] and all(row['holdings'] == holdings for row in earlier)
securities = {
 s: ObservedSecurity(s,'SSE' if s.startswith('SH') else 'SZSE',D(q['open']),D(q['close']),q['volume'],100,D('.01'),
                     False,q['is_st'],D(q['limit_up']) if q['limit_up'] else None,
                     D(q['limit_down']) if q['limit_down'] else None,q['corporate_action_clear'],report['tencent_sha256'],
                     q['prior_volume'])
 for s,q in evidence['market'].items()
}
market=ObservedSession(current,previous,following,session_time(session,9,30),session_time(session,15),
    datetime.fromisoformat(report['observed_at']),report['top20_target_id'],report['tencent_sha256'],securities)
market.validate(datetime.now(UTC))
fees = FeeSchedule('top20-8bp-5bp-min5-v1',D('.0008'),D('.0005'),D('5'))
intents,audit = decision(policy=target.policy,scores=target.scores,signal_session=target.score_session,
    generated_at=target.generated_at,execution_at=target.execution_at,market=market,holdings=holdings,
    holding_counts={symbol:len(earlier) for symbol in holdings},cash=D(earlier[-1]['cash']),fees=fees,
    expected_runtime=target.native_runtime)
print(json.dumps({'native_runtime':audit['native_runtime'],'projected_sells':audit['projected_sells'],
                  'intents':[{'symbol':i.symbol,'side':i.side.value,'quantity':i.quantity} for i in intents]}))
'''


def run_native(args, report, market):
    encoded = base64.b64encode(NATIVE.encode()).decode()
    python = f"import base64; exec(base64.b64decode('{encoded}'))"
    shell = shlex.join(["env", "LIVE_TRADING_ENABLED=false", "PYTHONPATH=" + args.source + "/src:" + args.source,
                        args.python, "-B", "-c", python])
    command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=7",
               "-p", str(args.port), args.host, shell]
    prepared = json.dumps({"root": args.account_root, "report": report, "market": market}).encode()
    run = subprocess.run(command, input=prepared, capture_output=True, timeout=45)
    check(run.returncode == 0, run.stderr.decode("utf-8", errors="replace"))
    return json.loads(run.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--account-root", required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    report, market = market_inputs(args.evidence)
    report["top20_read_only_native"] = run_native(args, report, market)
    intents = report["top20_read_only_native"]["intents"]
    check(all(row["symbol"] in report["required_symbols"] for row in intents), "native candidate outside critical cover")
    write_json(args.output, report)
    print(json.dumps({"quote_matches": report["observed_stocks"], "required_symbols": len(report["required_symbols"]),
                      "intents": intents}))


if __name__ == "__main__":
    main()
