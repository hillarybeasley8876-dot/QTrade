"""Normalize previously settled, read-only Top20 daily PAPER reports."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path


def export(directory, output, last):
    rows = []
    for path in sorted(directory.glob("????-??-??.json")):
        if path.stem > last:
            continue
        entry = json.loads(path.read_text())
        if entry["session"] != path.stem or entry["LIVE_TRADING_ENABLED"] is not False:
            raise ValueError(f"Unexpected account or session in {path}")
        nav, cash = Decimal(entry["net_asset_value"]), Decimal(entry["cash"])
        fills = entry["fills"]
        rows.append({
            "session": path.stem, "nav_cny": nav, "cash_cny": cash,
            "stock_exposure_fraction": (nav - cash) / nav,
            "fills": len(fills), "fees_cny": sum(Decimal(row["fee"]) for row in fills),
            "market_manifest_sha256": entry["market_evidence"],
        })
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), rows[0]["session"], rows[-1]["session"], rows[-1]["nav_cny"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("last")
    args = parser.parse_args()
    export(args.directory, args.output, args.last)
