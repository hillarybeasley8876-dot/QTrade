"""Fit an expanding-point-in-time regularized linear net-yield ranking."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_panel import FEATURES, digest
from screen_factors import BLOCKS, clock_with_blocks, daily_results, summarize
from slot_labels import evaluation_inputs, lots_affordable, slot_outcomes


def load_panel(root, controls):
    return (pd.read_parquet(root / "features.parquet"), pd.read_parquet(root / "clock.parquet"),
            pd.read_parquet(controls / "controls.parquet"))


def prepare(features):
    signal = features.loc[features["score_eligible"].eq(True), ["signal_session", "instrument",
                                                                "signal_raw_close", *FEATURES]].dropna()
    signal = signal.loc[lots_affordable(signal.signal_raw_close * 1.0005, 6000) > 0].copy()
    signal[FEATURES] = signal.groupby("signal_session")[FEATURES].rank(pct=True) * 2 - 1
    for name in ("r3", "r5"):
        signal[f"abs_{name}"] = signal[name].abs()
    return signal.sort_values(["signal_session", "instrument"]).reset_index(drop=True)


def predict(train, current, columns, estimator):
    X = train[columns].to_numpy()
    Y = train[["excess", "net_cny"]].to_numpy() / 6000
    inputs = current[columns].to_numpy()
    if estimator == "lightgbm":
        from lightgbm import LGBMRegressor

        params = {"n_estimators": 80, "learning_rate": .05, "num_leaves": 7,
                  "min_child_samples": 500, "reg_lambda": 30, "n_jobs": 2,
                  "random_state": 610, "deterministic": True, "force_col_wise": True,
                  "verbosity": -1}
        models = [LGBMRegressor(**params).fit(X, label) for label in Y.T]
        return np.column_stack([model.booster_.predict(inputs) for model in models]), {
            "parameters": params, "model_text": [model.booster_.model_to_string() for model in models]}
    y_mean = Y.mean(axis=0)
    reg = .01 * len(X)
    coeff = np.linalg.solve(X.T @ X + reg * np.eye(X.shape[1]), X.T @ (Y - y_mean))
    return inputs @ coeff + y_mean, {"coefficients": coeff.tolist(), "intercepts": y_mean.tolist(), "fixed_l2": .01}


def evaluate_fold(signal, history, clock, controls, etf, start, end, horizon, estimator):
    endpoint = f"h{horizon}_exit_session"
    known = history.loc[history[endpoint].notna() & history[endpoint].lt(start)]
    training_dates = sorted(known["signal_session"].unique())[-252:]
    train = known.loc[known["signal_session"].isin(training_dates)]
    if len(training_dates) < 60:
        raise ValueError(f"Insufficient causal training history for {start}: {len(training_dates)}")
    current = signal.loc[signal["signal_session"].between(start, end)].copy()
    columns = [*FEATURES, "abs_r3", "abs_r5"]
    current[["estimate_excess", "estimate_net"]], model_receipt = predict(train, current, columns, estimator)
    files, result_days = {}, []
    for model, available in (
        (f"{estimator}_h{horizon}", current),
        (f"{estimator}_h{horizon}_cash", current.loc[current.estimate_excess.gt(0) & current.estimate_net.gt(0)]),
    ):
        scores = available.sort_values(["signal_session", "estimate_excess", "instrument"],
                                       ascending=[True, False, True], kind="stable").copy()
        scores["rank"] = scores.groupby("signal_session").cumcount() + 1
        files[model] = scores.loc[scores["rank"].le(20), ["signal_session", "instrument", "rank", "estimate_excess"]]
        selected = scores.loc[scores["rank"].le(4), ["signal_session", "instrument", "signal_raw_close"]].copy()
        selected["model_id"] = model
        window = clock_with_blocks(clock, horizon)
        window = window.loc[window.signal_session.between(start, end)]
        subset = selected.loc[selected.signal_session.isin(window.signal_session)]
        inputs = evaluation_inputs(subset, clock, controls, etf, horizon) if not subset.empty else None
        for slip in (5, 10):
            if inputs is None:
                rows = window.assign(model_id=model, net_excess_cny=0., stock_cny=0., etf_cny=0.,
                                     selected=0, sent=0, known=0, spent=0., horizon=horizon, slip_bp=slip, budget=6000)
            else:
                outcome = slot_outcomes(inputs, budget=6000, slip_bp=slip)
                rows, _ = daily_results(window, inputs[subset.columns], outcome, horizon, slip, [model], 6000)
            result_days.append(rows)
    pins = {"first": start, "last": end, "fit_rows": len(train), "fit_date_count": len(training_dates),
            "label_last": str(train[endpoint].max()), "columns": columns, **model_receipt}
    return files, result_days, pins


def run(development, development_controls, tail, etf_csv, output, estimator):
    old, old_clock, old_controls = load_panel(development, development_controls)
    new, new_clock, new_controls = load_panel(tail, tail)
    features = prepare(pd.concat([old, new], ignore_index=True))
    clock = pd.concat([old_clock, new_clock], ignore_index=True)
    controls = pd.concat([old_controls, new_controls], ignore_index=True)
    etf = pd.read_csv(etf_csv, dtype={"date": str}).set_index("date")["hfq_open"]
    scores, daily, receipts = {}, [], {}
    old_signals = features.loc[features["signal_session"].le("2026-10-29"),
                               ["signal_session", "instrument", "signal_raw_close"]]
    for horizon in (3, 5):
        label_inputs = evaluation_inputs(old_signals, old_clock, old_controls, etf, horizon)
        labels = slot_outcomes(label_inputs, budget=6000, slip_bp=5)
        labels["excess"] = labels["net_cny"] - labels["etf_cny"]
        observed = label_inputs[["signal_session", "instrument", "exit_session"]].join(labels[["excess", "net_cny"]])
        observed = observed.rename(columns={"exit_session": f"h{horizon}_exit_session"}).dropna()
        history = observed.merge(features[["signal_session", "instrument", *FEATURES, "abs_r3", "abs_r5"]],
                                 on=["signal_session", "instrument"], validate="one_to_one")
        for name, start, end in BLOCKS[1:]:
            ranked, results, evidence = evaluate_fold(
                features, history, clock, controls, etf, start, end, horizon, estimator)
            receipts[f"h{horizon}_{name}"] = evidence
            for model, part in ranked.items():
                scores.setdefault(model, []).append(part)
            daily.extend(results)
    output.mkdir(parents=True, exist_ok=False)
    for model, pieces in scores.items():
        ranking = pd.concat(pieces).rename(columns={"signal_session": "signal_date", "instrument": "symbol",
                                                    "estimate_excess": "score"})
        ranking["model_id"] = model
        ranking["score_source"] = f"causal-net-{estimator}-v1"
        ranking.to_csv(output / f"{model}.csv", index=False, float_format="%.17g")
    records = pd.concat(daily, ignore_index=True)
    records.to_csv(output / "daily.csv", index=False)
    summarize(records).to_csv(output / "summary.csv", index=False)
    (output / "receipt.json").write_text(json.dumps({"folds": receipts, "live_trading_enabled": False,
        "inputs": {str(path): digest(path) for path in [*development.glob("*.parquet"),
                   development_controls / "controls.parquet",
                   *tail.glob("*.parquet"), etf_csv]}}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("development", "development_controls", "tail", "etf_csv", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--estimator", choices=("linear", "lightgbm"), default="linear")
    args = cli.parse_args()
    run(args.development, args.development_controls, args.tail, args.etf_csv, args.output, args.estimator)
