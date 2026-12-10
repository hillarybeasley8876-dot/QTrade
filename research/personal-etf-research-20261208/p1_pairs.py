"""Compare the stock-state gate with its same-calendar H3 control."""

import csv
from decimal import Decimal as D
import json
from pathlib import Path


CAPITAL = D(30000)
ROOT = Path(__file__).resolve().parent
PAIRS = {
    "original-common-prefix": ("S00-dev-v1", "S02-dev-v1"),
    "independent-late-window": ("S00-late-v1", "S02-late-v1"),
    "first-dividend-pass": ("S00-dividends-v2", "S02-dividends-v2"),
    "second-dividend-pass": ("S00-dividends-v3", "S02-dividends-v3"),
    "matched-dividend-replay": ("S00-dividends-v3", "S02-dividends-v4"),
}


def daily(case):
    folder = ROOT / "p1-readback" / case
    with (folder / "native-4/daily.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    credits = folder / "dividend-credits.json"
    if credits.exists():
        cash_movements = {row["session"]: D(0) for row in rows}
        with (folder / "native-4/fills.csv").open(encoding="utf-8", newline="") as file:
            for fill in csv.DictReader(file):
                amount = D(fill["price"]) * int(fill["quantity"])
                cash_movements[fill["session"]] += (amount if fill["side"] == "SELL" else -amount) - D(fill["fee"])
        for event in json.loads(credits.read_bytes())["credits"]:
            cash_movements[event["pay"]] += D(event["credited_cny"])
        cash = CAPITAL
        for row in rows:
            cash += cash_movements[row["session"]]
            if cash != D(row["cash_cny"]):
                raise ValueError(f"Cash from fills and dividends disagrees for {case}/{row['session']}")
    return rows


def changes(navs):
    return [value - prior for prior, value in zip([CAPITAL, *navs], navs)]


def audit_pair(pair, control, gated):
    paths = [daily(control), daily(gated)]
    count = min(map(len, paths))
    if not count:
        raise ValueError(f"No paired settlement for {pair}")
    control_days, gated_days = (rows[:count] for rows in paths)
    sessions = [row["session"] for row in control_days]
    if sessions != [row["session"] for row in gated_days] or sessions != sorted(set(sessions)):
        raise ValueError(f"Non-matching settlement paths for {pair}")
    one, two = ([D(row["nav_cny"]) for row in days] for days in (control_days, gated_days))
    differences = [gate - base for base, gate in zip(changes(one), changes(two))]
    best = max(range(count), key=differences.__getitem__)
    result = {"pair": pair, "first": sessions[0], "last_common": sessions[-1], "sessions": count,
              "control_sessions": len(paths[0]), "gated_sessions": len(paths[1]),
              "incremental_pnl_cny": two[-1] - one[-1], "largest_incremental_day": sessions[best],
              "incremental_without_largest_day_cny": two[-1] - one[-1] - differences[best]}
    for role, days, navs in (("control", control_days, one), ("gated", gated_days, two)):
        peak, drawdown = CAPITAL, D(0)
        for value in navs:
            peak = max(peak, value)
            drawdown = max(drawdown, 1 - value / peak)
        result.update({f"{role}_net_pnl_cny": navs[-1] - CAPITAL, f"{role}_max_drawdown": drawdown,
                       f"{role}_fees_cny": sum(D(row["fees_cny"]) for row in days),
                       f"{role}_avg_exposure": sum(D(row["stock_exposure_fraction"]) for row in days) / count,
                       f"{role}_buy_fills": sum(int(row["bought_count"]) for row in days)})
    return result


if __name__ == "__main__":
    rows = [audit_pair(name, *cases) for name, cases in PAIRS.items()]
    with (ROOT / "p1-paired-comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
