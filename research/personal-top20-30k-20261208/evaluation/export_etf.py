"""Export RAW ETF quotes from the historical benchmark and verified shared manifests."""

import argparse
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd


def export(historical, shared, top20, start, end, output):
    frame = pd.read_parquet(historical)
    if frame["date"].duplicated().any() or not frame["instrument"].eq("sh.510300").all():
        raise ValueError("Invalid ETF historical archive")
    columns = ("open", "close", "volume", "hfq_open", "hfq_close", "preclose")
    rows = []
    historical_digest = sha256(historical.read_bytes()).hexdigest()
    for row in frame.loc[(frame["date"] >= start) & (frame["date"] <= end)].to_dict("records"):
        if not row["raw_valid"] or row["tradestatus"] != "1":
            raise ValueError(f"Historical RAW ETF quote unavailable on {row['date']}")
        rows.append({
            "date": row["date"], **{key: row[key] for key in columns},
            "source_kind": "PINNED_HISTORICAL_ETF",
            "source_sha256": historical_digest, "published_at": row["source_observed_at"],
        })

    historical_end = frame["date"].max()
    state = json.loads((shared / "state.json").read_text())
    for day in state["processed_sessions"]:
        if not max(historical_end, start) < day <= end:
            continue
        receipt = top20 / f"{day}-benchmark.json"
        reference = json.loads(receipt.read_text())["source_sha256"] if receipt.exists() else None
        found = {}
        for path in (shared / "snapshots" / day).glob("*/benchmark-observation.json"):
            content = path.read_bytes()
            pin = sha256(content).hexdigest()
            if reference and reference != pin:
                continue
            manifest = json.loads(path.with_name("manifest.json").read_text())
            manifest_pin = manifest.get("benchmark_observation_sha256")
            if manifest["sessions"][-1] != day or (manifest_pin is not None and manifest_pin != pin):
                continue
            observations = json.loads(content).get("observations", {})
            if reference is None and manifest_pin is None:
                intake = shared / "collection" / day / "sh.510300.json"
                if not intake.is_file() or json.loads(intake.read_text()).get("observations") != observations:
                    continue
            raw = observations.get("raw", {}).get("rows", [])
            hfq = observations.get("hfq", {}).get("rows", [])
            if len(raw) != 1 or len(hfq) != 1:
                continue
            if any(row["date"] != day or row["code"] != "sh.510300" or row["tradestatus"] != "1"
                   for row in (*raw, *hfq)):
                continue
            values = (raw[0]["open"], raw[0]["close"], raw[0]["volume"], hfq[0]["open"],
                      hfq[0]["close"], raw[0]["preclose"])
            key = tuple(Decimal(str(value)) for value in values)
            publication = manifest["observed_at"]
            if key not in found or publication < found[key]["published_at"]:
                found[key] = {
                    "date": day, **dict(zip(columns, values, strict=True)),
                    "source_kind": "TOP20_LEDGER_PIN" if reference else "CONSISTENT_SHARED_SNAPSHOT",
                    "source_sha256": pin, "published_at": publication,
                }
        if len(found) != 1:
            raise ValueError(f"Ambiguous or missing shared ETF quote on {day} ({len(found)} values)")
        rows.append(next(iter(found.values())))

    fieldnames = ["date", "raw_open", "raw_close", "raw_volume", "hfq_open", "hfq_close",
                  "preclose", "source_kind", "source_sha256", "published_at"]
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            for name in ("open", "close", "volume"):
                row[f"raw_{name}"] = row.pop(name)
            writer.writerow(row)
    return len(rows), rows[0]["date"], rows[-1]["date"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical", type=Path)
    parser.add_argument("shared", type=Path)
    parser.add_argument("top20_sessions", type=Path)
    parser.add_argument("first")
    parser.add_argument("last")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(*export(args.historical, args.shared, args.top20_sessions, args.first, args.last, args.output))
