"""Verify and attribute a native Top20 PAPER day from the recorded market manifest."""

import argparse
from decimal import Decimal as D
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd


def read(path):
    return json.loads(path.read_bytes())


def attribute(previous_path, current_path, shared):
    previous, current = read(previous_path), read(current_path)
    day = current["session"]
    quote_pin = current["market_evidence"]
    snapshots = [path for path in (shared / day).glob("*/manifest.json")
                 if sha256(path.read_bytes()).hexdigest() == quote_pin]
    if len(snapshots) != 1:
        raise ValueError("Unique executed market manifest required")
    manifest_path = snapshots[0]
    manifest = read(manifest_path)
    symbols = previous["holdings"].keys() | current["holdings"].keys()
    changes = []
    cash = D(previous["cash"])
    prev_total = D(0)
    new_total = D(0)
    for symbol in sorted(symbols):
        name = manifest["daily_files"][symbol]
        path = manifest_path.parent / name
        if sha256(path.read_bytes()).hexdigest() != manifest["files"][name]["sha256"]:
            raise ValueError(f"Changed input quote for {symbol}")
        rows = pd.read_parquet(path, columns=["date", "raw_valid", "preclose", "close"])
        row = rows.loc[rows["date"].eq(day)].to_dict("records")
        if len(row) != 1 or not row[0]["raw_valid"]:
            raise ValueError(f"Unverifiable closing quote for {symbol}")
        pre, close = (D(str(row[0][key])) for key in ("preclose", "close"))
        old_qty = previous["holdings"].get(symbol, 0)
        new_qty = current["holdings"].get(symbol, 0)
        prior_market_value = old_qty * pre
        market_value = new_qty * close
        prev_total += prior_market_value
        new_total += market_value
        signed_value, fees, signed_quantity = D(0), D(0), 0
        for fill in current["fills"]:
            if fill["symbol"] != symbol:
                continue
            quantity = fill["quantity"] if fill["side"] == "BUY" else -fill["quantity"]
            signed_quantity += quantity
            signed_value += quantity * D(fill["price"])
            fees += D(fill["fee"])
        if new_qty != old_qty + signed_quantity:
            raise ValueError(f"Position quantity differs from fill ledger for {symbol}")
        cash -= signed_value + fees
        changes.append({"symbol": symbol, "prior_shares": old_qty, "close_shares": new_qty,
                        "prior_market_value_cny": prior_market_value, "market_value_cny": market_value,
                        "fees_cny": fees,
                        "day_net_pnl_cny": market_value - prior_market_value - signed_value - fees})
    previous_nav, closing_nav = D(previous["net_asset_value"]), D(current["net_asset_value"])
    day_pnl = closing_nav - previous_nav
    if (prev_total + D(previous["cash"]) != previous_nav or cash + new_total != closing_nav
            or cash != D(current["cash"]) or sum(row["day_net_pnl_cny"] for row in changes) != day_pnl):
        raise ValueError("Account NAV and fill reconciliation failed")
    return {"session": day, "source_manifest_sha256": quote_pin, "day_net_pnl_cny": day_pnl,
            "changes": sorted(changes, key=lambda row: row["day_net_pnl_cny"], reverse=True)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("shared_snapshots", type=Path)
    args = parser.parse_args()
    print(json.dumps(attribute(args.previous, args.current, args.shared_snapshots), default=str, indent=2))
