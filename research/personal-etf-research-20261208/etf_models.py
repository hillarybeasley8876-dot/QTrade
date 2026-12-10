"""Fit small chronological ETF models and evaluate with the same ETF ledger."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

from etf_replay import BASELINES, TRADITIONAL, Market, Rules, execute, score_matrix, signals


def panel(market, ns):
    days = market.days
    features = {f"r{lag}": market.total.pct_change(lag, fill_method=None) for lag in (5, 10, 20, 60)}
    one_day = market.total.pct_change(fill_method=None)
    for lag in (10, 20, 60):
        features[f"vol{lag}"] = one_day.rolling(lag).std()
        features[f"ma{lag}"] = market.total / market.total.rolling(lag).mean() - 1
    features["dd60"] = market.total / market.total.rolling(60).max() - 1
    features["amount20change"] = market.amount / market.amount.shift(20) - 1
    features["r20_benchmark"] = pd.DataFrame(
        {symbol: features["r20"]["sh510300"] for symbol in market.symbols})
    blocks = [frame.stack().rename(name) for name, frame in features.items()]
    row = pd.concat(blocks, axis=1).dropna()
    row.index.names = ["date", "symbol"]
    keep = market.eligible.stack().reindex(row.index).eq(True)
    row = row.loc[keep].copy()
    row["category"] = row.index.get_level_values("symbol").map(market.categories)
    data = pd.get_dummies(row, columns=["category"], dtype=float).reset_index()
    X = data.drop(columns=["date", "symbol"]).to_numpy(dtype=float)
    eligible_date = data["date"]
    clock = pd.Series(days, index=days)
    opening = market.open.shift(-1)
    raw_returns = market.open.shift(-1 - ns) / opening - 1
    raw_returns = raw_returns.where(market.eligible)
    target = raw_returns.stack().reindex(row.index).to_numpy()
    # Fee proxy for a 9000 CNY slot, including two 5 CNY commissions and 10 bp baseline slip.
    raw_target = np.column_stack([target, target - (10 / 9000 + .001)])
    return data, X, raw_target, eligible_date.map(clock.shift(-1 - ns))


def ridge(features, target, weights, penalty):
    mean = np.average(features, weights=weights, axis=0)
    deviation = np.sqrt(np.average((features - mean) ** 2, weights=weights, axis=0))
    std = np.where(deviation > 1e-6, deviation, 1)
    centered = (features - mean) / std
    intercept = np.average(target, weights=weights)
    aw = weights[:, None] * centered
    coeff = np.linalg.solve(aw.T @ centered + np.eye(centered.shape[1]) * weights.sum() * penalty,
                            aw.T @ (target - intercept))
    return mean, std, intercept, coeff


def build_models(market, first):
    folds, matrices = [], {}
    for horizon in (5, 10):
        windows = pd.period_range(first, market.days[-1], freq="Q")
        feat, values, targets, endpoints = panel(market, horizon)
        for estimator in ("RIDGE", "SHALLOW"):
            codes = [f"ML_{estimator}_H{horizon}", f"ML_{estimator}_H{horizon}_POS"]
            accum = {key: [] for key in codes}
            for quarter in windows:
                qstart = quarter.start_time.date().isoformat()
                low = (quarter.start_time - pd.DateOffset(years=3)).date().isoformat()
                period_end = quarter.end_time.date().isoformat()
                # Start on the previous session so the first execution of the period can use a frozen score.
                target_first = market.days[market.start - 1] if quarter == windows[0] else qstart
                train = feat.date.ge(low) & endpoints.lt(target_first) & np.isfinite(targets[:, 1])
                predict = feat.date.between(target_first, period_end)
                if train.sum() < 500 or not predict.any():
                    continue
                x, tx = values[train], values[predict]
                y = targets[train, 1]
                count = feat.loc[train, "date"].value_counts()
                weight = feat.loc[train, "date"].map(1 / count).to_numpy()
                if estimator == "RIDGE":
                    mu, std, intercept, coeff = ridge(x, y, weight, .1)
                    raw = (tx - mu) / std @ coeff + intercept
                    identity = {"coef": coeff.tolist(), "intercept": intercept, "mean": mu.tolist(),
                                "std": std.tolist(), "l2": .1}
                else:
                    import lightgbm as lgb
                    model = lgb.LGBMRegressor(n_estimators=60, learning_rate=.05, num_leaves=7,
                                              min_child_samples=100, reg_lambda=8, n_jobs=2,
                                              random_state=305, deterministic=True, verbosity=-1)
                    model.fit(x, y, sample_weight=weight / weight.mean())
                    raw = model.booster_.predict(tx)
                    identity = {"model": model.booster_.model_to_string()}
                fold = feat.loc[predict, ["date", "symbol"]].copy()
                fold["value"] = raw
                accum[codes[0]].append(fold)
                accum[codes[1]].append(fold.loc[fold.value.gt(0)])
                folds.append({"estimator": estimator, "horizon": horizon, "first_prediction": target_first,
                              "max_training_exit": endpoints[train].max(), "rows": int(train.sum()),
                              "identity": identity})
            for key, parts in accum.items():
                if not parts:
                    continue
                matrices[key] = pd.concat(parts).drop_duplicates(["date", "symbol"], keep="last").pivot(
                    index="date", columns="symbol", values="value").reindex(index=market.days, columns=market.symbols)
    return matrices, folds


def baseline_set():
    candidates = [rule for rule in BASELINES if rule.name in {"C00", "C02", "C03", "C07"}]
    traditions = [rule for rule in TRADITIONAL if rule.name in {"E02", "E05_H3", "E06", "E07_LOWVOL"}]
    result = [*candidates, *traditions]
    for rule in (*traditions, *[x for x in candidates if x.name in {"C03", "C07"}]):
        result.extend(replace(rule, name=f"{rule.name}_SL{bp}", slip_bp=bp)
                      for bp in (10, 15))
        result.append(replace(rule, name=f"{rule.name}_GATE_PAIR", gate=not rule.gate))
    for rule in traditions:
        result.append(replace(rule, name=f"{rule.name}_R3", review=3, hold=3))
        result.append(replace(rule, name=f"{rule.name}_B45", budget=.45))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "calendar", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("first")
    cli.add_argument("last")
    cli.add_argument("--ml", action="store_true")
    args = cli.parse_args()
    market = Market(args.data, args.calendar, args.first, args.last)
    ingredients = signals(market)
    rules = baseline_set()
    scores = {rule.name: score_matrix(ingredients, rule) for rule in rules}
    if args.ml:
        forecasts, folds = build_models(market, args.first)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "model-folds.json").write_text(json.dumps(folds, indent=2) + "\n")
        scores.update(forecasts)
        rules.extend(Rules(key, "model_score") for key in forecasts)
    rows = execute(market, args.first + "/" + args.last, rules, scores, args.output)
    pd.DataFrame(rows).to_csv(args.output / "experiment_summary.csv", index=False)
