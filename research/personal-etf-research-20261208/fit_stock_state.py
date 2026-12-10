"""Causal H3 Ridge with price/market-state interactions in the personal pool."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from etf_models import ridge

OLD = Path(__file__).resolve().parents[1] / "personal-top20-30k-20261208"
sys.path.insert(0, str(OLD / "factors"))
from fit_net_rank import prepare
from slot_labels import evaluation_inputs, slot_outcomes


def run(output):
    factors = Path(os.environ.get("QTRADE_DATA_ROOT", Path.home() / "QTrade-data")) / OLD.name / "factors"
    controls = pd.read_parquet(factors / "controls-v1/controls.parquet")
    clock = pd.read_parquet(factors / "prepared-v1/clock.parquet")
    feature = prepare(pd.read_parquet(factors / "prepared-v1/features.parquet"))
    etf = pd.read_csv(factors.parent / "evaluation/etf-raw-provenance.csv").set_index("date")["hfq_open"]
    state = pd.read_csv("p1-scores/causal-market-state.csv", index_col="session")
    feature["width_x_r3"] = feature.r3 * ((feature.signal_session.map(state.breadth) - .5) * 2)
    feature["trend_x_r5"] = feature.r5 * feature.signal_session.map(state.trend).clip(-.2, .2) / .2
    feature["vol_x_r20"] = feature.r20 * feature.signal_session.map(state.market_vol).clip(0, .05) / .05
    names = ["r1", "r3", "r5", "r20", "vol20", "log_amount_ratio20", "abs_r3", "abs_r5",
             "width_x_r3", "trend_x_r5", "vol_x_r20"]
    feature = feature.dropna(subset=names)
    labels = evaluation_inputs(feature[["signal_session", "instrument", "signal_raw_close"]], clock, controls, etf, 3)
    scored = slot_outcomes(labels, budget=4500, slip_bp=5)
    target = (scored.net_cny - scored.etf_cny).to_numpy() / 4500
    X = feature[names].to_numpy()
    results = []
    windows = [
        ("2025-07-01", "2025-09-30"), ("2025-10-01", "2025-12-31"),
        ("2026-01-01", "2026-03-31"), ("2026-04-01", "2026-06-30"),
        ("2026-07-01", "2026-10-29"),
    ]
    cards = []
    for first, last in windows:
        train = labels.exit_session.lt(first) & np.isfinite(target)
        past = sorted(labels.loc[train, "signal_session"].unique())[-252:]
        train &= labels.signal_session.isin(past)
        score = labels.signal_session.between(first, last)
        counts = labels.loc[train, "signal_session"].value_counts()
        weights = labels.loc[train, "signal_session"].map(1 / counts).to_numpy()
        mean, std, alpha, beta = ridge(X[train], target[train], weights, .025)
        current = labels.loc[score, ["signal_session", "instrument"]].copy()
        current["score"] = (X[score] - mean) / std @ beta + alpha
        current.sort_values(["signal_session", "score", "instrument"], ascending=[True, False, True], inplace=True)
        current["rank"] = current.groupby("signal_session").cumcount() + 1
        results.append(current.loc[current["rank"].le(20)])
        cards.append({"first": first, "last": last, "training_label_endpoint_max": labels.loc[train, "exit_session"].max(),
                      "fit_rows": int(train.sum()), "columns": names, "beta": beta.tolist(),
                      "mean": mean.tolist(), "std": std.tolist(), "alpha": alpha})
    scored = pd.concat(results).rename(columns={"signal_session": "signal_date", "instrument": "symbol"})
    scored["model_id"] = "S04"
    scored["score_source"] = "four-seat-h3-ridge-market-interaction-v1"
    scored[["signal_date", "symbol", "rank", "score", "model_id", "score_source"]].to_csv(
        output / "S04.csv", index=False, float_format="%.17g")
    (output / "S04-folds.json").write_text(json.dumps({"folds": cards,
        "ranking_sha256": sha256((output / "S04.csv").read_bytes()).hexdigest()}, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    run(cli.parse_args().output)
