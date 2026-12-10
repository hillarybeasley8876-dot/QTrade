"""Fetch the two public Money Tree tables and audit overlap with a QTrade close."""
import argparse
import csv
from datetime import date, datetime, timezone
from decimal import Decimal
import hashlib
import io
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import urllib.request


FIELDS = {
    "daily_kline": "symbol,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount",
    "adj_factor": "symbol,trade_date,adj_factor",
}


def parse_table(data, dataset, day):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    if reader.fieldnames != FIELDS[dataset].split(","):
        raise ValueError(f"{dataset}: unexpected CSV header")
    rows = {}
    for row in reader:
        code = row["symbol"]
        if (not re.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)", code) or code in rows
                or row["trade_date"] != day or None in row):
            raise ValueError(f"{dataset}: invalid date or identity for {code}")
        required = ("adj_factor",) if dataset == "adj_factor" else (
            "open", "high", "low", "close", "pre_close", "vol", "amount")
        values = {k: Decimal(row[k]) for k in required}
        if any(not v.is_finite() or v <= 0 for v in values.values()):
            raise ValueError(f"{dataset}: invalid value for {code}")
        if dataset == "daily_kline" and not (
            values["low"] <= min(values["open"], values["close"])
            <= max(values["open"], values["close"]) <= values["high"]
        ):
            raise ValueError(f"{code}: invalid OHLC")
        rows[code] = row
    if not rows:
        raise ValueError("empty table")
    return rows


def table(root, dataset, day):
    url = f"https://money-tree.eyunzhu.com/{dataset}/date/{day}.csv"
    path = root / f"{dataset}-{day}.csv"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        info = json.loads(receipt.read_bytes())
        data = path.read_bytes()
        if info["url"] != url or info["sha256"] != hashlib.sha256(data).hexdigest():
            raise ValueError(f"archived source changed: {path.name}")
        return parse_table(data, dataset, day)
    with urllib.request.urlopen(url, timeout=30) as response:
        data = response.read(16_000_001)
    observed = datetime.now(timezone.utc).isoformat()
    if len(data) > 16_000_000:
        raise ValueError("response exceeds daily source size limit")
    rows = parse_table(data, dataset, day)
    info = dict(url=url, sha256=hashlib.sha256(data).hexdigest(), observed_at=observed)
    # Install complete files without overwriting an earlier observation. A retry
    # after interruption may complete the receipt only for identical CSV bytes.
    with TemporaryDirectory(dir=root) as staging:
        staged_data = Path(staging) / path.name
        staged_data.write_bytes(data)
        try:
            os.link(staged_data, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"conflicting archived response: {path.name}")
        staged_info = Path(staging) / receipt.name
        staged_info.write_text(json.dumps(info, indent=2), encoding="utf-8")
        try:
            os.link(staged_info, receipt)
        except FileExistsError:
            return table(root, dataset, day)
    return rows


def audit(root, anchor, previous, target):
    if previous >= target:
        raise ValueError("anchor must precede target")
    previous, target = (d.strftime("%Y%m%d") for d in (previous, target))
    root.mkdir(parents=True, exist_ok=True)
    prior, today = [table(root, "daily_kline", d) for d in (previous, target)]
    f0, f1 = [table(root, "adj_factor", d) for d in (previous, target)]
    with anchor.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    codes = {r["symbol"] for r in rows}
    if len(codes) != len(rows) or not codes or {r["date"].replace("-", "") for r in rows} != {previous}:
        raise ValueError("invalid anchor grid")
    overlap = 0
    max_amount_difference = Decimal(0)
    for r in rows:
        code = r["symbol"]
        if r["tradestatus"] != "1" or code == "510300.SH":
            continue
        q = prior[code]
        for field, source in (("open", "open"), ("high", "high"), ("low", "low"),
                              ("close", "close"), ("preclose", "pre_close")):
            if Decimal(r[field]) != Decimal(q[source]):
                raise ValueError(f"{code}: {field} overlap mismatch")
        if Decimal(r["volume"]) != Decimal(q["vol"]) * 100:
            raise ValueError(f"{code}: volume overlap mismatch")
        difference = abs(Decimal(r["amount"]) - Decimal(q["amount"]) * 1000)
        if difference > Decimal("0.50"):
            raise ValueError(f"{code}: amount overlap mismatch")
        max_amount_difference = max(difference, max_amount_difference)
        overlap += 1
    if not overlap or any(code not in f1 for code in codes & today.keys()):
        raise ValueError("missing overlap or target factor")
    return dict(source="Money Tree", previous=previous, target=target,
                status="STOCK_CSV_OVERLAP_VERIFIED", anchor_sha256=hashlib.sha256(anchor.read_bytes()).hexdigest(),
                universe=len(codes), overlap_trading_stocks=overlap, target_market_rows=len(today),
                target_universe_stock_rows=len(codes & today.keys()),
                maximum_amount_difference_cny=str(max_amount_difference),
                changed_factors=sorted(c for c in codes & f0.keys() & f1.keys()
                                       if Decimal(f0[c]["adj_factor"]) != Decimal(f1[c]["adj_factor"])))


def check_target_quotes(root, target, candidate):
    stock = table(root, "daily_kline", target.strftime("%Y%m%d"))
    evidence = json.loads(candidate.read_bytes())
    if evidence["session"] != target.isoformat():
        raise ValueError("Tencent quote date mismatch")
    count = 0
    max_volume = max_amount = Decimal(0)
    for symbol, quote in evidence["quotes"].items():
        if symbol == "SH510300":
            continue
        code = symbol[2:] + "." + symbol[:2]
        row = stock.get(code)
        if (row is not None) != (quote["quote_state"] == "OBSERVED_TRADE"):
            raise ValueError(f"{code}: inconsistent trade observation")
        if row is None:
            continue
        if quote["quote_at"][:10] != target.isoformat():
            raise ValueError(f"{code}: stale quote")
        for key in ("open", "high", "low", "close", "preclose"):
            csv_key = "pre_close" if key == "preclose" else key
            if Decimal(quote[key]) != Decimal(row[csv_key]):
                raise ValueError(f"{code}: inconsistent {key}")
        quantity = abs(Decimal(quote["volume_lots"]) - Decimal(row["vol"]))
        amount = abs(Decimal(quote["amount_cny"]) - Decimal(row["amount"]) * 1000)
        if quantity > 1 or amount > 1:
            raise ValueError(f"{code}: inconsistent volume or amount")
        max_volume, max_amount = max(max_volume, quantity), max(max_amount, amount)
        count += 1
    return dict(matched_stocks=count, maximum_volume_difference_lots=str(max_volume),
                maximum_amount_difference_cny=str(max_amount),
                quote_file_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest())



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("anchor", type=Path)
    parser.add_argument("previous", type=date.fromisoformat)
    parser.add_argument("target", type=date.fromisoformat)
    parser.add_argument("--tencent", type=Path)
    args = parser.parse_args()
    result = audit(args.output, args.anchor, args.previous, args.target)
    if args.tencent:
        comparison = check_target_quotes(args.output, args.target, args.tencent)
        if comparison["matched_stocks"] != result["target_universe_stock_rows"]:
            raise ValueError("cross-source trading coverage differs")
        result["target_cross_source"] = comparison
    print(json.dumps(result, indent=2))
