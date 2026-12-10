"""Estimate the net five-session value of ranked shares in archived M4."""

import argparse
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import build_h10_panel as native
from qtrade.research.personal import corporate_actions, fees


def label_candidates(candidates, reference, contract_path, cash_source, output):
    request = native.read_json(reference)
    prep = Path(request["preparation_root"])
    pins = {}
    manifest = native.read_json(native.verify(prep / "market-preparation.json", request["preparation_sha256"], pins))
    contract = native.read_json(contract_path)
    calendar = manifest["calendar"]
    calendar_index = pd.DatetimeIndex(calendar, name="datetime")
    offsets = {day: idx for idx, day in enumerate(calendar)}
    signal_offsets = calendar_index.get_indexer(pd.to_datetime(candidates["signal_session"]))
    if min(signal_offsets) < 0:
        raise ValueError("Signal outside the original evidence calendar")
    market_path = native.verify(Path(request["market_closes_path"]), request["market_closes_sha256"], pins)
    closes = pd.read_parquet(market_path)["close"]
    ma60 = closes.rolling(60, min_periods=60).mean()
    budgets = pd.DataFrame({"close": closes, "ma60": ma60})
    selected = budgets.reindex(pd.to_datetime(candidates["signal_session"]))
    candidates["budget"] = np.where(selected["close"] >= selected["ma60"], 5000, 2500)
    if selected.isna().any().any():
        raise ValueError("Signal date without an observed MA60")
    actions_path = Path(request["corporate_actions"]["root"])
    actions = corporate_actions.ActionEvidence(actions_path, request["corporate_actions"]["sha256"], calendar)
    event_by_code = defaultdict(list)
    for event in actions.events:
        event_by_code[event.instrument].append(event)
    action_references = {frozenset(item["event_ids"]): item for item in actions.references}
    cash = native.load_cash_operator(cash_source)
    fee = {budget: native.Fees(contract["fees"], calendar, fees, slot_budget=budget) for budget in (2500, 5000)}
    max_gap = Decimal(contract["max_buy_gap_fraction"])
    source_root = Path(manifest["source_root"])
    buffers = native.new_buffers(len(candidates))
    for code, positions in candidates.groupby("instrument", sort=True).indices.items():
        vendor = code[:2].lower() + "." + code[2:]
        vendor_name = f"daily/{vendor}.parquet"
        raw_name = f"raw-quotes/{code}.parquet"
        path = native.verify(source_root / vendor_name, manifest["source_original_pins"][vendor_name], pins)
        source = pq.read_table(path, columns=native.RAW_PROBE_COLUMNS).to_pydict()
        if source["date"] != calendar or any(item != vendor for item in source["instrument"]):
            raise ValueError(f"Vendor calendar or instrument mismatch for {code}")
        raw = native.projection(source)
        native_path = native.verify(prep / raw_name, manifest["files"][raw_name], pins)
        native.reconcile_native(raw, pd.read_parquet(native_path, columns=native.QUOTE_FIELDS), calendar_index)
        events = native.prepare_events(event_by_code[code], action_references, calendar, offsets, source, raw)
        for budget, cost in fee.items():
            rows = positions[candidates["budget"].to_numpy()[positions] == budget]
            native.evaluate_code(rows, signal_offsets[rows], calendar, raw, cost, max_gap, events, cash,
                                 buffers, holding_sessions=5)
    actions.verify_unchanged()
    candidates["signal_offset"] = signal_offsets
    candidates["label_endpoint"] = buffers["endpoint"]
    candidates["label_known_at"] = pd.to_datetime(buffers["known_at"], utc=True)
    candidates["label_cny"] = buffers["label"] * candidates["budget"]
    candidates["label_state"] = [native.STATES[key].replace("H10", "H5") for key in buffers["state"]]
    candidates["planned_shares"] = buffers["planned_shares"]
    candidates["entered_shares"] = buffers["entered_shares"]
    candidates.to_parquet(output / "economic-labels.parquet", index=False)
    return pins


def forecast(candidates):
    dates = pd.to_datetime(candidates["entry_session"])
    if dates.isna().any():
        raise ValueError("Expected a dated execution session for each score")
    candidates["decision_time"] = dates.dt.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=9, minutes=15)
    candidates["volatility_half"] = np.where(candidates["vol20"] <= candidates.groupby("signal_session")["vol20"].transform("median"), "low", "high")
    candidates.loc[candidates["vol20"].isna(), "volatility_half"] = None
    candidates["rank_group"] = pd.cut(candidates["rank"], [0, 3, 10, 20], labels=False)
    forecasts = []
    for day, rows in candidates.groupby("signal_session", sort=True):
        offset = rows["signal_offset"].iat[0]
        cutoff = rows["decision_time"].iat[0]
        budget = rows["budget"].iat[0]
        history = candidates.loc[
            candidates["signal_offset"].between(offset - 252, offset - 22)
            & (candidates["label_endpoint"] < offset)
            & (candidates["budget"] == budget)
            & (candidates["label_known_at"].isna() | (candidates["label_known_at"] < cutoff))
            & candidates["label_cny"].notna()
        ]
        means = history.groupby("signal_session")["label_cny"].mean()
        prior = means.mean() if len(means) >= 30 else None
        grouped = history.groupby(["rank_group", "volatility_half", "signal_session"])["label_cny"].mean()
        cells = grouped.groupby(level=[0, 1]).agg(["count", "sum"])
        values = {}
        if prior is not None and rows["volatility_half"].notna().all():
            for row in rows.itertuples():
                key = (row.rank_group, row.volatility_half)
                if key not in cells.index or cells.at[key, "count"] < 10:
                    values.clear()
                    break
                sample = cells.loc[key]
                values[row.instrument] = float((sample["sum"] + 20 * prior) / (sample["count"] + 20))
        original = rows.sort_values("rank")["instrument"].tolist()[:3]
        rescored = sorted(values, key=lambda code: -values[code])[:3] if values else original
        forecasts.append({
            "signal": str(pd.Timestamp(day).date()),
            "training_dates": len(means),
            "missing_historical_clock_rows": int(history["label_known_at"].isna().sum()),
            "budget_cny": int(budget),
            "expected_cny": values,
            "original_head": original,
            "rescored_head": rescored,
        })
    return forecasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--cash-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    candidates = pd.read_parquet(args.heads, columns=["signal_session", "entry_session", "instrument", "rank", "vol20"])
    candidates = candidates.loc[candidates["rank"].between(1, 20)]
    candidates = candidates.sort_values(["signal_session", "rank"]).reset_index(drop=True)
    if candidates.duplicated(["signal_session", "instrument"]).any() or not candidates.groupby("signal_session").size().eq(20).all():
        raise ValueError("Expected distinct, original top-20 score rows")
    args.out.mkdir()
    pins = label_candidates(candidates, args.reference, args.contract, args.cash_source, args.out)
    for path in (args.heads, args.reference, args.contract, args.cash_source, Path(__file__), Path(native.__file__)):
        pins[str(path)] = native.digest_file(path)
    result = {
        "scope": "RETROSPECTIVE_REFERENCE_SLOT_TRAINING_EDGES",
        "observed_label_states": candidates["label_state"].value_counts().to_dict(),
        "input_sha256": pins,
        "forecasts": forecast(candidates),
    }
    (args.out / "forecasts.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
