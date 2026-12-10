"""Recompute native case cash and fee arithmetic from the independent fill export."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from decimal import Decimal as D, ROUND_HALF_UP
import json
from pathlib import Path

from compare_account import digest, read_rows


def cent(value):
    return value.quantize(D(".01"), rounding=ROUND_HALF_UP)


def audit(directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    fills = read_rows(directory / "fills.csv")
    days = read_rows(directory / "daily.csv")
    if summary["case"] != "native-4":
        raise ValueError("The independent check is specific to the native four-seat account")
    if len(days) != summary["completed_sessions"] or not days:
        raise ValueError("Unexpected settled day count")
    daily_fills, units = defaultdict(list), Counter()
    for fill in fills:
        daily_fills[fill["session"]].append(fill)
    cash = D(summary["opening_cash_cny"])
    last_day = days[-1]["session"]
    fees, slip = D(0), D(0)
    stopped = False
    for day in days:
        session = day["session"]
        observed_fees, observed_slip = D(0), D(0)
        sides = Counter()
        for fill in daily_fills.pop(session, []):
            symbol, side = fill["symbol"], fill["side"]
            qty, price, raw = int(fill["quantity"]), D(fill["price"]), D(fill["raw_open"])
            if qty < 100 or qty % 100 or side not in ("BUY", "SELL") or fill["signal_date"] >= session:
                raise ValueError(f"Invalid frozen execution on {session}")
            if side == "BUY" and stopped:
                raise ValueError("Risk freeze permitted a later buy")
            sign = 1 if side == "BUY" else -1
            gross = price * qty
            ref_fee = cent(max(D(5), gross * D(".0005"))) + cent(gross * D(".00001"))
            if side == "SELL":
                ref_fee += cent(gross * D(".0005"))
            if price != raw * (1 + sign * D(".0005")) or ref_fee != D(fill["fee"]):
                raise ValueError(f"Independent fee or slipped price mismatch on {session}")
            units[symbol] += sign * qty
            cash -= sign * gross + ref_fee
            observed_fees += ref_fee
            observed_slip += abs(price - raw) * qty
            sides[side] += 1
            if units[symbol] < 0 or cash < 0:
                raise ValueError(f"Negative holdings or cash on {session}")
        closed_holding_count = sum(qty > 0 for qty in units.values())
        nav = D(day["nav_cny"])
        if (cash != D(day["cash_cny"]) or closed_holding_count != int(day["holding_count"])
                or observed_fees != D(day["fees_cny"]) or observed_slip != D(day["slippage_cny"])
                or sides["BUY"] != int(day["bought_count"]) or sides["SELL"] != int(day["sold_count"])
                or (nav - cash) / nav != D(day["stock_exposure_fraction"])):
            raise ValueError(f"Daily fills or NAV bridge mismatch on {session}")
        fees += observed_fees
        slip += observed_slip
        stopped |= day["risk_stop"] == "True"
    if (D(summary["last_verified_nav_cny"]) != nav or last_day != summary["last_complete"]
            or any(day <= last_day for day in daily_fills)):
        raise ValueError("The reported complete prefix differs from the exported ledger")
    return {"completed_sessions": len(days), "last_settled": last_day, "nav_cny": nav, "fees_cny": fees,
            "slippage_cny": slip, "cash_cny": cash,
            "inputs_sha256": {path: digest(directory / path) for path in ("daily.csv", "fills.csv", "summary.json")}}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs="+", type=Path)
    args = cli.parse_args()
    print(json.dumps({str(path.parent.name): audit(path) for path in args.paths}, default=str, indent=2))
