"""Check and seal one session for the existing PAPER close input contract."""
from __future__ import annotations

import argparse
import csv
from datetime import UTC, date, datetime, time
from decimal import Decimal
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

REPO = Path(__file__).resolve().parents[2]
COLLECTORS = REPO / "scripts" / "free_shared_source_20261130"
PERSONAL = REPO.parent / "personal" / "src"
sys.path[:0] = [str(COLLECTORS), str(REPO / "scripts"), str(PERSONAL)]

from collect_tencent_quotes import SHANGHAI
from free_shared_market_csv import audit, check_target_quotes, parse_table
from qtrade.research import personal_alternate_close as native
from verify_frozen_inputs import validated_snapshot

NATIVE_SOURCE_PIN = "7b9381f091eb7c2d35bdbd7cdd77118781ec095e9e12805f58bf768419b41407"
ETF = "SH510300"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def read_doc(root, name):
    return json.loads((root / name).read_bytes())


def quote_code(code):
    return code[:2].lower() + "." + code[2:]


def symbol_code(symbol):
    number, venue = symbol.split(".")
    return venue + number


def valid_adjusted(value):
    if not value:
        return False
    n = Decimal(value)
    return n.is_finite() and n > 0


def read_money(root, day, now):
    result, clocks = {}, []
    for dataset in ("daily_kline", "adj_factor"):
        key = "money-tree/" + dataset + "-" + day.strftime("%Y%m%d")
        data = (root / (key + ".csv")).read_bytes()
        info = read_doc(root, key + ".json")
        clock = datetime.fromisoformat(info["observed_at"])
        url = f"https://money-tree.eyunzhu.com/{dataset}/date/{day:%Y%m%d}.csv"
        require(info["url"] == url and info["sha256"] == digest(data)
                and datetime.combine(day, time(16, 30), SHANGHAI) <= clock <= now,
                "Money Tree physical source or time mismatch: " + key)
        result[dataset] = parse_table(data, dataset, day.strftime("%Y%m%d"))
        clocks.append(clock)
    return result, clocks


def file_paths(root, anchor_name, prior, day, quote_snapshot):
    paths = {"frozen-targets.json", "prior-manifest.json", "prior-benchmark-observation.json",
             "tencent-universe-manifest.json", anchor_name, "tencent/quote-candidate.json"}
    paths.update("tencent/" + batch["raw_file"] for batch in quote_snapshot["batches"])
    paths.update("etf/" + name for name in (
        "etf-candidate.json", "tencent-raw-daily.json", "tencent-raw-daily.receipt.json",
        "yahoo-daily.json", "yahoo-daily.receipt.json"))
    paths.update("money-tree/" + dataset + "-" + d.strftime("%Y%m%d") + "." + ext
                 for dataset in ("daily_kline", "adj_factor")
                 for d in (prior, day) for ext in ("csv", "json"))
    if (root / "actions/sources.json").is_file():
        notices = read_doc(root, "actions/sources.json")
        for code, receipt in notices.items():
            name = "actions/" + code + ".pdf"
            require(code.isascii() and len(code) == 6 and code.isdigit()
                    and receipt["sha256"] == digest((root / name).read_bytes()),
                    "corporate-action original pin mismatch")
            paths.add(name)
            if receipt.get("index_raw_sha256"):
                index = "actions/" + code + "-official-index.json"
                require(receipt["index_raw_sha256"] == digest((root / index).read_bytes()),
                        "official index original pin mismatch")
                paths.add(index)
        paths.add("actions/sources.json")
        review = root / "actions/review.json"
        if review.is_file():
            metadata = read_doc(root, "actions/review.json")
            require(metadata["state"] == "OFFICIAL_PDFS_REVIEWED"
                    and metadata["session"] == day.isoformat()
                    and set(metadata["actions"]) == set(notices),
                    "official notice verification scope differs")
            paths.add("actions/review.json")
    return sorted(paths)


def validate(root, prior, day):
    source_bytes = Path(native.__file__).read_bytes().replace(b"\r\n", b"\n")
    require(digest(source_bytes) == NATIVE_SOURCE_PIN, "PAPER reader revision differs from 12/01")
    now = datetime.now(UTC)
    opening = datetime.combine(day, time(9, 30), SHANGHAI)
    gate = datetime.combine(day, time(16, 30), SHANGHAI)
    close = datetime.combine(day, time(15), SHANGHAI)
    require(prior < day and gate <= now, "today's source gate is not open")
    prior_day, target_day = prior.isoformat(), day.isoformat()
    prior_doc = read_doc(root, "prior-manifest.json")
    prior_pin = digest((root / "prior-manifest.json").read_bytes())
    etf_pin = digest((root / "prior-benchmark-observation.json").read_bytes())
    prior_etf = read_doc(root, "prior-benchmark-observation.json")
    universe_manifest = read_doc(root, "tencent-universe-manifest.json")
    universe_pin = digest((root / "tencent-universe-manifest.json").read_bytes())
    instruments = prior_doc["instruments"]
    require(prior_doc["sessions"][-1] == prior_day
            and prior_doc.get("benchmark_observation_sha256", etf_pin) == etf_pin
            and prior_doc["live_trading_enabled"] is False
            and len(set(instruments)) == len(instruments) == 2759
            and set(instruments) == set(universe_manifest["instruments"])
            and prior_etf["state"] == "OBSERVED" and prior_etf["session"] == prior_day,
            "prior native source does not match the frozen 2759-stock scope")
    bench = {}
    for kind in ("raw", "hfq"):
        row, = prior_etf["observations"][kind]["rows"]
        require(row["date"] == prior_day, "prior ETF date mismatch")
        bench[kind] = row

    frozen = read_doc(root, "frozen-targets.json")
    top, p4 = frozen["top20"], frozen["p4"]
    require(frozen["session"] == target_day
            and top["action"] == "MARK_ONLY" and len(top["holdings"]) == 20
            and datetime.fromisoformat(top["execution_at"]) == opening
            and p4["source_session"] == prior_day and p4["source_pin"] == prior_pin
            and datetime.fromisoformat(top["frozen_at"]) < opening
            and datetime.fromisoformat(p4["frozen_at"]) < opening,
            "unexpected or unbound frozen account inputs")
    required = set(top["holdings"]) | set(p4["positions"]) | set(p4["ranked_entry"]) | {ETF}

    anchor_name = f"anchor-{prior:%Y%m%d}.csv"
    anchor_blob = (root / anchor_name).read_bytes()
    reader = csv.DictReader(io.StringIO(anchor_blob.decode("utf-8-sig"), newline=""))
    anchor = {}
    for row in reader:
        compact = symbol_code(row["symbol"])
        require(compact not in anchor and row["date"] == prior_day, "duplicate or stale anchor")
        anchor[compact] = row
    scope = set(instruments) | {ETF}
    require(set(anchor) == scope and required <= scope, "account or anchor falls outside prior scope")
    require(all(Decimal(anchor[ETF][field]) == Decimal(bench["raw"][field])
                for field in ("open", "high", "low", "close", "preclose", "volume", "amount"))
            and Decimal(anchor[ETF]["hfq_close"]) == Decimal(bench["hfq"]["close"]),
            "retained ETF CSV row does not match native benchmark captures")

    retained, retained_clocks = read_money(root, prior, now)
    market, market_clocks = read_money(root, day, now)
    quotes, last_quote, quote_pin = validated_snapshot(root / "tencent", close, scope)
    quote_snapshot = read_doc(root, "tencent/quote-candidate.json")
    qclock = datetime.fromisoformat(last_quote)
    require(qclock >= gate and quote_snapshot["universe_manifest_sha256"] == universe_pin
            and datetime.fromisoformat(quote_snapshot["started_at"]) >= gate
            and all(gate <= datetime.fromisoformat(batch["requested_at"])
                    <= datetime.fromisoformat(batch["observed_at"]) <= qclock <= now
                    for batch in quote_snapshot["batches"]),
            "Tencent batch clock or universe receipt mismatch")
    result = audit(root / "money-tree", root / anchor_name, prior, day)
    comparison = check_target_quotes(root / "money-tree", day, root / "tencent/quote-candidate.json")
    require(result["universe"] == len(scope) and comparison["matched_stocks"] == result["target_universe_stock_rows"]
            and comparison["quote_file_sha256"] == quote_pin,
            "Money Tree and Tencent did not cover the same observed stock set")

    hards = {}
    adjusted = set()
    traded = set()
    volume_gap = amount_gap = Decimal(0)
    for compact in sorted(instruments):
        a = anchor[compact]
        if a["tradestatus"] == "1":
            hards[quote_code(compact)] = {"adjustment_valid": valid_adjusted(a["hfq_close"]),
                                         "hfq_close": a["hfq_close"], "close": a["close"]}
        bar = market["daily_kline"].get(a["symbol"])
        if bar is None:
            continue
        q = quotes[compact]
        volume = Decimal(bar["vol"]) * 100
        require(volume == volume.to_integral_value(), "noninteger Money Tree shares: " + compact)
        vol = abs(volume - Decimal(q["volume_shares_rounded"]))
        amt = abs(Decimal(bar["amount"]) * 1000 - Decimal(q["amount_cny"]))
        require(vol <= 50 and amt <= Decimal("0.50"), "current wire unit precision mismatch: " + compact)
        volume_gap, amount_gap = max(volume_gap, vol), max(amount_gap, amt)
        traded.add(compact)
        if (a["tradestatus"] == "1" and hards[quote_code(compact)]["adjustment_valid"]
                and a["symbol"] not in result["changed_factors"]
                and a["symbol"] in retained["adj_factor"] and a["symbol"] in market["adj_factor"]
                and Decimal(bar["pre_close"]) == Decimal(a["close"])):
            adjusted.add(compact)
    require(len(hards) == result["overlap_trading_stocks"]
            and len(traded) == comparison["matched_stocks"],
            "independent native anchor and current raw counts differ")
    require(required - {ETF} <= adjusted,
            "unverified mandatory price or HFQ continuity: " + ",".join(sorted(required - {ETF} - adjusted)))

    etf = read_doc(root, "etf/etf-candidate.json")
    etf_clocks = [datetime.fromisoformat(etf["observed_at"])]
    for name in ("tencent_raw_chart", "yahoo_daily_chart"):
        ref = etf["evidence"][name]
        requested, observed = (datetime.fromisoformat(ref[k]) for k in ("requested_at", "observed_at"))
        require(gate <= requested <= observed <= now, "ETF source clock outside this window")
        etf_clocks.append(observed)
    clocks = max(qclock, *retained_clocks, *market_clocks, *etf_clocks)
    changed = sorted(quote_code(symbol_code(code)) for code in result["changed_factors"])
    required_native = sorted(quote_code(code) for code in required)
    valuation = Decimal(top["cash"]) + sum(Decimal(market["daily_kline"][anchor[symbol]["symbol"]]["close"]) * qty
                                           for symbol, qty in top["holdings"].items())
    source_audit = {
        "state": "CROSS_SOURCE_AND_REQUIRED_INSTRUMENTS_VERIFIED",
        "session": target_day, "anchor_session": prior_day,
        "source_observed_at": clocks.isoformat(),
        "observed_stocks": len(traded), "expected_stock_adjusted": len(adjusted),
        "price_field_comparisons": len(traded) * 5, "checked_instruments": len(scope),
        "tencent_batches": len(quote_snapshot["batches"]), "tencent_quote_states": quote_snapshot["quote_states"],
        "anchor": result, "comparison": comparison,
        "max_current_turnover_delta_cny": str(amount_gap),
        "max_current_rounded_volume_delta_shares": str(volume_gap),
        "currently_lacking_anchored_hfq": sorted(quote_code(code) for code in traded - adjusted),
        "critical_instruments": sorted(required),
        "critical_bars": {
            code: {field: quotes[code][field] for field in ("open", "high", "low", "close", "preclose", "is_st")}
            for code in sorted(required)},
        "etf": {k: etf[k] for k in ("close", "volume", "amount_cny", "factor", "observed_at")},
        "independent_expected_top20_nav_cny": str(valuation),
        "live_trading_enabled": False, "broker_orders_enabled": False,
    }
    files = file_paths(root, anchor_name, prior, day, quote_snapshot)
    for name in files:
        path = root / name
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root),
                "source evidence escapes requested directory: " + name)
    pins = {name: digest((root / name).read_bytes()) for name in files}
    source_audit_blob = json_bytes(source_audit)
    pins["source-audit.json"] = digest(source_audit_blob)
    manifest = {
        "schema_version": native.DAILY_INPUT_SCHEMA, "session": target_day, "anchor_session": prior_day,
        "anchor_manifest_sha256": prior_pin, "anchor_benchmark_sha256": etf_pin,
        "expected_prior_stock_raw": len(hards), "expected_stock_raw": len(traded),
        "expected_stock_adjusted": len(adjusted), "factor_changed_instruments": changed,
        "required_observed_instruments": required_native, "files": pins,
        "live_trading_enabled": False, "broker_orders_enabled": False,
    }
    manifest_blob = json_bytes(manifest)
    window = native.CloseWindow(target_day, prior_day, prior_pin, etf_pin, len(hards),
                                len(traded), len(adjusted), frozenset(changed))
    records, counts, clock = native._records(
        root, pins, hards, bench, None, sorted(quote_code(code) for code in scope),
        digest(manifest_blob), now, window)
    require(max(clock, *retained_clocks) == clocks and len(records) == len(scope)
            and counts["stock_raw"] == counts["cross_source_matched_stocks"] == counts["current_st_status_verified"]
            == len(traded) and counts["stock_adjusted"] == len(adjusted)
            and all(records[code]["state"] == "OBSERVED" for code in required_native),
            "existing native contract did not reproduce the independent closure")
    return manifest, manifest_blob, source_audit, source_audit_blob


def seal(root, manifest, manifest_blob, source_audit_blob):
    names = ("input", "input-manifest.json", "input-source.zip", "source-audit.json")
    require(not any((root / name).exists() for name in names), "input output already exists")
    with TemporaryDirectory(dir=root, prefix="staging-input-") as current:
        staging = Path(current)
        stage_input = staging / "input"
        for name, expected in manifest["files"].items():
            blob = source_audit_blob if name == "source-audit.json" else (root / name).read_bytes()
            require(digest(blob) == expected, "source bytes changed during sealing: " + name)
            destination = stage_input / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(blob)
        input_manifest = stage_input / "input-manifest.json"
        input_manifest.write_bytes(manifest_blob)
        native._input({"path": str(input_manifest), "sha256": digest(manifest_blob)})
        archive = staging / "input-source.zip"
        names = sorted([*manifest["files"], "input-manifest.json"])
        with ZipFile(archive, "x", compression=ZIP_DEFLATED) as zipped:
            for name in names:
                zipped.write(stage_input / name, "input/" + name)
        with ZipFile(archive) as zipped:
            require(zipped.namelist() == ["input/" + name for name in names] and zipped.testzip() is None,
                    "archive fileset or CRC mismatch")
            for name in names:
                expected = digest(manifest_blob) if name == "input-manifest.json" else manifest["files"][name]
                require(digest(zipped.read("input/" + name)) == expected, "archive pins differ from input")
        for name, blob in (("source-audit.json", source_audit_blob), ("input-manifest.json", manifest_blob)):
            with (root / name).open("xb") as stream:
                stream.write(blob)
        stage_input.rename(root / "input")
        archive.rename(root / "input-source.zip")
    return digest((root / "input-source.zip").read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("prior", type=date.fromisoformat)
    parser.add_argument("day", type=date.fromisoformat)
    parser.add_argument("--check", action="store_true", help="validate sources without creating the input archive")
    args = parser.parse_args()
    directory = args.evidence.resolve()
    manifest, body, audit_data, audit_blob = validate(directory, args.prior, args.day)
    summary = {
        "state": "VERIFIED" if args.check else "SEALED_AND_VERIFIED",
        "observed_at": datetime.now(UTC).isoformat(),
        "input_manifest_sha256": digest(body),
        "stock_raw": manifest["expected_stock_raw"],
        "stock_hfq": manifest["expected_stock_adjusted"],
        "prior_stock_raw": manifest["expected_prior_stock_raw"],
        "required_instruments": len(manifest["required_observed_instruments"]),
        "factor_changed": manifest["factor_changed_instruments"],
        "source_observed_at": audit_data["source_observed_at"],
        "expected_top20_nav_cny": audit_data["independent_expected_top20_nav_cny"],
        "etf": audit_data["etf"],
    }
    if not args.check:
        summary["archive_sha256"] = seal(directory, manifest, body, audit_blob)
        with (directory / "input-verification.json").open("xb") as out:
            out.write(json_bytes(summary))
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
