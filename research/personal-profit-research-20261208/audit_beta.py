"""Compare lagged 20-session ETF beta across archived allocation views."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import pandas as pd


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decisions", type=Path)
    parser.add_argument("quotes", type=Path)
    parser.add_argument("benchmark", type=Path)
    args = parser.parse_args()
    data = json.loads(args.decisions.read_text(encoding="utf-8"))
    names = ["top3", "affordable_from_top5", "actual_fills"]
    ranked = pd.DataFrame(
        {"group": group, "signal": day["signal"], "instrument": code}
        for day in data["review_days"] if day["risk_accepts_new"]
        for group in names for code in day[group]
    )
    source = pd.read_parquet(args.quotes, columns=["date", "instrument", "hfq_open", "raw_valid",
                                                  "adjustment_valid", "tradestatus"])
    source = source[source["instrument"].isin(ranked["instrument"])].copy()
    valid = source["raw_valid"] & source["adjustment_valid"] & source["tradestatus"].eq("1") & source["hfq_open"].gt(0)
    source.loc[~valid, "hfq_open"] = None
    history = source.pivot(index="date", columns="instrument", values="hfq_open").sort_index()
    trade_dates = pd.to_datetime(history.index)
    etf = pd.read_parquet(args.benchmark)["open"].reindex(trade_dates).pct_change(fill_method=None)
    etf.index = history.index
    returns = history.pct_change(fill_method=None)
    denominator = etf.rolling(20, min_periods=20).var()
    betas = returns.rolling(20, min_periods=20).cov(etf).div(denominator, axis=0)
    ranked["beta_as_of_signal_open"] = [betas.at[r.signal, r.instrument] for r in ranked.itertuples()]
    grouped = ranked.groupby(["group", "signal"])["beta_as_of_signal_open"].mean().unstack(0)
    matched = grouped.dropna(subset=names)
    result = {
        "scope": "ARCHIVED_ALLOCATION_LAGGED_OPEN_TO_OPEN_BETA",
        "complete_dates_on_all_arms": len(matched),
        "mean_beta_by_view_on_complete_dates": matched[names].mean().to_dict(),
        "median_beta_by_view_on_complete_dates": matched[names].median().to_dict(),
        "individual_beta_counts_by_view": ranked.groupby("group")["beta_as_of_signal_open"].count().to_dict(),
        "input_sha256": {path.name: digest(path) for path in (args.decisions, args.quotes, args.benchmark)},
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
