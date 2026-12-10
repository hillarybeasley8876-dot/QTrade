"""Prepare causal P1 market state and paired copies of the archived H3 ranking."""

import argparse
import json
from pathlib import Path

import pandas as pd


def build_state(raw, candidates, etf, matched_daily, clock):
    session = "signal_session"
    prices = raw.pivot(index="date", columns="instrument", values="hfq_close")
    eligibility = candidates.pivot(index=session, columns="instrument", values="score_eligible")
    ma20 = prices.rolling(20, min_periods=20).mean()
    possible = ma20.notna() & prices.notna() & eligibility.reindex_like(prices).eq(True)
    breadth = (prices.gt(ma20) & possible).sum(axis=1) / possible.sum(axis=1).replace(0, float("nan"))
    returns = prices.pct_change(fill_method=None).where(possible)
    dispersion = returns.std(axis=1).rolling(20).mean()
    benchmark = etf.set_index("date")["hfq_close"]
    trend = benchmark.pct_change(20, fill_method=None)
    vol = benchmark.pct_change(fill_method=None).rolling(20).std()
    premium = matched_daily.loc[(matched_daily.model_id == "linear_h3") & (matched_daily.slip_bp == 5)
                                & (matched_daily.horizon == 3)].set_index(session)["net_excess_cny"]
    known = clock[[session, "h3_exit_session"]].copy()
    known["value"] = known[session].map(premium)
    realized = known.dropna().groupby("h3_exit_session")["value"].mean().sort_index()
    clean = pd.DataFrame({"breadth": breadth, "trend": trend, "market_vol": vol, "dispersion": dispersion})
    clean["mature_h3_excess_20"] = realized.reindex(clean.index).rolling(20, min_periods=12).mean()
    return clean


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--previous", type=Path, required=True)
    cli.add_argument("--quotes", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    old = args.previous
    daily = pd.read_parquet(args.quotes, columns=["date", "instrument", "hfq_close", "adjustment_valid"])
    daily["hfq_close"] = daily.hfq_close.where(daily.adjustment_valid.eq(True))
    source = old / "factors"
    state = build_state(daily, pd.read_parquet(source / "prepared-v1/features.parquet"),
                        pd.read_csv(old / "evaluation/etf-raw-provenance.csv"),
                        pd.read_csv(source / "net-linear-v1/daily.csv"),
                        pd.read_parquet(source / "prepared-v1/clock.parquet"))
    h3 = pd.read_csv(source / "net-linear-v1/linear_h3.csv")
    h5 = pd.read_csv(source / "net-linear-v1/linear_h5.csv")
    state["breadth_gate"] = state.breadth.gt(.5) & state.trend.gt(0)
    state["return_gate"] = state.mature_h3_excess_20.gt(0)
    state["vol_gate"] = state.market_vol.le(state.market_vol.shift().rolling(126, min_periods=60).median())
    masks = {
        "S00": None, "S01": None, "S02": "breadth_gate", "S03": "return_gate",
        "S07": "vol_gate", "S08": "breadth_gate", "S09": "return_gate",
    }
    args.output.mkdir(exist_ok=False, parents=True)
    state.to_csv(args.output / "causal-market-state.csv", index_label="session")
    coverage = {}
    for name, mask in masks.items():
        ranking = h5.copy() if name == "S08" else h3.copy()
        if mask:
            eligible = ranking.signal_date.map(state[mask]).eq(True)
            ranking.loc[~eligible, "score_source"] = "known_gate_closed"
        ranking["model_id"] = name
        ranking.to_csv(args.output / f"{name}.csv", index=False)
        daily_mask = ranking.groupby("signal_date")["score_source"].first()
        coverage[name] = {"dates": len(daily_mask), "dates_gate_closed": int(daily_mask.eq("known_gate_closed").sum())}
    (args.output / "gate-receipt.json").write_text(json.dumps(coverage, indent=2) + "\n")


if __name__ == "__main__":
    main()
