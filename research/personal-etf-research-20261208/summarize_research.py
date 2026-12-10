"""Assemble fee-aware independent and lagged-exposure benchmark comparisons."""

import argparse
from datetime import date
from decimal import Decimal as D
from functools import lru_cache
import json
from pathlib import Path

import pandas as pd

from etf_replay import BASELINES, Market, Rules, replay, score_matrix, signals


def annualized_return(first, last, status, ending_nav):
    elapsed = (date.fromisoformat(last) - date.fromisoformat(first)).days
    if status == "COMPLETE_RESEARCH" and elapsed >= 365 and float(ending_nav) > 0:
        return (float(ending_nav) / 30000) ** (365.2425 / elapsed) - 1
    return None


@lru_cache(maxsize=40)
def comparisons(root, first, last, primary):
    market = Market(root, Path("calendar.json"), first, last)
    ingredients = signals(market)
    baseline = next(rule for rule in BASELINES if rule.name == primary)
    book, missing = replay(market, baseline, score_matrix(ingredients, baseline))
    if missing:
        raise ValueError(f"Comparator has an unexpected gap: {missing}")
    return market, book.nav


def account_metrics(data_root, funds, history, row, primary):
    first, last = history.iloc[0].session, history.iloc[-1].session
    market, independent = comparisons(data_root, first, last, primary)
    lagged = Rules("LAGGED_510300", "allocated_comparison", review=1, slots=1, budget=1, cap=1,
                   min_trade=0, hold=1, gate=False)
    exposure = {line.session: D(str(line.stock_exposure_fraction)) for line in history.itertuples(index=False)}
    reference, missing = replay(market, lagged, market.total, exposure)
    if missing:
        raise ValueError(f"Lagged comparator ended unexpectedly: {missing}")
    pnl = history.nav_cny.diff().fillna(history.nav_cny.iloc[0] - 30000)
    annual_nav = history.groupby(history.session.str[:4]).nav_cny.last()
    annual = annual_nav.diff().fillna(annual_nav.iloc[0] - 30000)
    quarterly_nav = history.groupby(pd.PeriodIndex(history.session, freq="Q")).nav_cny.last()
    quarterly = quarterly_nav.diff().fillna(quarterly_nav.iloc[0] - 30000)
    ended = D(str(history.nav_cny.iloc[-1]))
    summary = {
        "available_etf_count": len(funds) if funds is not None else None, "primary_reference": primary,
        "annualized_return": annualized_return(first, last, row["status"], ended),
        "primary_reference_net_cny": round(float(independent - 30000), 2),
        "incremental_profit_cny": round(float(ended - independent), 2),
        "incremental_return_pp": round(float((ended - independent) / 300), 4),
        "lagged_exposure_etf_net_cny": round(float(reference.nav - 30000), 2),
        "lagged_exposure_incremental_profit_cny": round(float(ended - reference.nav), 2),
        "pnl_without_best_day_cny": round(float(ended - 30000) - pnl.max(), 2),
        "best_day": history.iloc[int(pnl.values.argmax())].session,
        "positive_year_count": int((annual > 0).sum()),
        "annual_pnl_cny": json.dumps(annual.round(2).to_dict()),
        "quarterly_pnl_cny": json.dumps({str(key): round(value, 2) for key, value in quarterly.items()}),
        "worst_year": annual.idxmin(),
        "worst_year_pnl_cny": round(annual.min(), 2),
    }
    row.update(summary)
    return row


def etf_result(directory):
    scope = json.loads((directory / "market-restrictions.json").read_bytes())
    revised = (directory.name == "stability-qualified-v3" or "E06" in directory.name
               or directory.name.endswith("_data-v2"))
    market_data = Path("data-v2") if revised else Path("data-v1")
    if directory.name == "bond-duration-native-v1":
        market_data = Path("data-511260-native-v1")
    elif directory.name.endswith("_data-511260-v1"):
        market_data = Path("data-511260-v1")
    for row in pd.read_csv(directory / "experiment_summary.csv").to_dict("records"):
        code = row["strategy_id"]
        group = "P0-C" if code.startswith("C") else "P0-A"
        primary = "C02" if group == "P0-C" else "C03"
        history = pd.read_csv(directory / f"{code}-daily.csv")
        if row["status"] != "COMPLETE_RESEARCH":
            decision = "PREFIX_ONLY_NOT_ELIGIBLE"
        elif float(row["max_drawdown"]) > .10:
            decision = "HISTORICAL_10PCT_EXCEEDED"
        elif group == "P0-A":
            decision = ("ACTIVE_LATER_PERIOD_ADVANTAGE_NOT_STABLE"
                        if code.startswith("E06_B50") else "DIAGNOSTIC_NO_ADMISSION")
        else:
            decision = "REFERENCE"
        if directory.name == "native-final-v3" and code in {"C03_NATIVE_SL5", "C07_NATIVE_SL5"}:
            decision = "PROSPECTIVE_PAPER_STARTED"
        if decision == "REFERENCE" and code.startswith("C07_10Y"):
            decision = "BOND_DURATION_SENSITIVITY_ONLY"
        row.update(direction=group, experiment=directory.name, decision=decision)
        yield account_metrics(market_data, scope["available"], history, row, primary)


def stock_result(root):
    for run in sorted(root.glob("*/native-4/summary.json")):
        code = run.parents[1].name
        r = json.loads(run.read_bytes())
        prefix = pd.read_csv(run.with_name("daily.csv"))
        if prefix.empty:
            continue
        net = float(r["last_verified_nav_cny"]) - 30_000
        dd = 1 - prefix.nav_cny / prefix.nav_cny.cummax().clip(lower=30_000)
        r_attrs = json.loads((run.parents[1] / "paired-receipt.json").read_bytes())
        status = "PREFIX_ONLY" if r["halted"] else "COMPLETE_RESEARCH"
        reason = (r["halted"]["day"] + ":" + str(r["halted"]["blocked"])) if r["halted"] else ""
        row = {
            "strategy_id": r_attrs["strategy"], "experiment": code, "direction": "P1-B", "window": code,
            "start": r["first_session"], "end": "2026-10-30", "last_settled": r["last_complete"],
            "status": status, "missing_or_stop_note": reason, "risk_stop_first": r["first_drawdown_stop"],
            "sessions": r["completed_sessions"], "nav_cny": float(r["last_verified_nav_cny"]), "net_profit_cny": net,
            "final_return": net / 30000, "max_drawdown": dd.max(),
            "fee_cny": prefix.fees_cny.sum(), "fill_count": int((prefix.bought_count + prefix.sold_count).sum()),
            "turnover_cny": prefix.traded_value_cny.sum(), "mean_exposure": prefix.stock_exposure_fraction.mean(),
            "risk_stopped_days": int(prefix.risk_stop.sum()), "decision": "STOCK_NO_ADMISSION",
            "parameters": json.dumps({"review": r_attrs["review_interval"], "hold": r_attrs["minimum_holding"],
                                      "gross": .60, "single": .20, "slots": 4}),
        }
        yield account_metrics(Path("data-v1"), None, prefix, row, "C02")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("etf_runs", nargs="+", type=Path)
    cli.add_argument("--stocks", type=Path, required=True)
    args = cli.parse_args()
    rows = [row for run in args.etf_runs for row in etf_result(run)]
    rows.extend(stock_result(args.stocks))
    pd.DataFrame(rows).to_csv("experiment_summary.csv", index=False)
