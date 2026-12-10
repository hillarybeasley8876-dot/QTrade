"""Export a published PAPER market snapshot with its original pinned parquet inputs."""
import argparse
import csv
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


def digest(body):
    return hashlib.sha256(body).hexdigest()


def export(feed, day, destination):
    import pyarrow.parquet as parquet

    state = json.loads((feed / "state.json").read_bytes())
    if state["last_session"] != day:
        raise ValueError("source checkpoint has not published the requested session")
    snapshot = Path(next(iter(state["history_files"].values()))).parent.parent.resolve()
    if snapshot.parent != (feed / "snapshots" / day).resolve():
        raise ValueError("source checkpoint points outside the session")
    bundle = json.loads((snapshot / "bundle.json").read_bytes())
    manifest_data = (snapshot / "manifest.json").read_bytes()
    manifest = json.loads(manifest_data)
    if (bundle["manifest_pin"] != digest(manifest_data)
            or datetime.fromisoformat(bundle["observed_at"]).tzinfo is None
            or manifest["sessions"][-1] != day or manifest["live_trading_enabled"] is not False):
        raise ValueError("invalid source manifest binding")
    rows = bundle["last_rows"]
    universe = set(manifest["instruments"])
    if (set(manifest["daily_files"]) != universe
            or set(manifest["daily_files"].values()) != set(manifest["files"])
            or manifest["expected_symbols"] != len(universe) + 1
            or {c.replace(".", "").upper() for c in rows} != universe):
        raise ValueError("unexpected universe or shard set")
    summary = io.StringIO(newline="")
    fields = ("instrument date list_state tradestatus is_st raw_valid adjustment_valid open high "
              "low close preclose volume amount hfq_open hfq_high hfq_low hfq_close factor "
              "score_eligible source_observed_at").split()
    writer = csv.DictWriter(summary, fields, extrasaction="ignore")
    writer.writeheader()
    etf_data = (snapshot / "benchmark-observation.json").read_bytes()
    etf = json.loads(etf_data)
    if etf["instrument"] != "sh.510300" or etf["session"] != day:
        raise ValueError("wrong benchmark identity")
    receipt = dict(market_session=day, observed_at=bundle["observed_at"],
                   manifest_sha256=bundle["manifest_pin"], checked_instruments=manifest["expected_symbols"],
                   observed_instruments=manifest["actual_observed_symbols"], stock_shards=len(universe),
                   valid_stock_raw_bars=0, valid_stock_adjustments=0,
                   benchmark_sha256=digest(etf_data), live_trading_enabled=False)
    if destination.exists():
        raise FileExistsError(destination)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", manifest_data)
            archive.writestr("benchmark-observation.json", etf_data)
            for symbol, name in sorted(manifest["daily_files"].items()):
                if name != f"daily/{symbol}.parquet" or not symbol.isalnum():
                    raise ValueError("unexpected shard name")
                body = (snapshot / name).read_bytes()
                if digest(body) != manifest["files"][name]["sha256"]:
                    raise ValueError(f"shard checksum mismatch for {symbol}")
                data = parquet.read_table(io.BytesIO(body), columns=fields).to_pylist()
                if [r["date"] for r in data] != manifest["sessions"]:
                    raise ValueError(f"wrong session grid for {symbol}")
                last = data[-1]
                if last["instrument"].replace(".", "").upper() != symbol:
                    raise ValueError(f"wrong instrument for {symbol}")
                writer.writerow(last)
                receipt["valid_stock_raw_bars"] += int(last["raw_valid"] is True)
                receipt["valid_stock_adjustments"] += int(last["adjustment_valid"] is True)
                archive.writestr(name, body)
            archive.writestr("stocks.csv", summary.getvalue().encode("utf-8-sig"))
            archive.writestr("export-receipt.json", json.dumps(receipt, indent=2))
        os.link(temp, destination)
    finally:
        temp.unlink(missing_ok=True)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feed", type=Path)
    parser.add_argument("day")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.feed, args.day, args.destination)))
