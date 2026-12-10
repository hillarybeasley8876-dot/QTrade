"""Read-only sampling of the frozen P3 parquet inputs for an economic H10 label."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from hashlib import file_digest, sha256
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ANCHORS = {
    "2024-03-18": "train", "2024-08-15": "train", "2025-01-15": "train",
    "2025-07-01": "train", "2026-01-28": "train", "2026-06-12": "train",
    "2026-09-14": "valid", "2026-10-08": "test",
}
CUTOFF = {"train": "2026-06-30", "valid": "2026-09-30", "test": "2026-10-29"}
N_PER_DAY = 8
SLOT = Decimal("2500")
SLIP = Decimal("0.0005")
FEN = Decimal("0.01")
REQUEST_SHA = "7dd4f728f84ee94b58ec9d772af64ce1c6f28982f08057ab494c02ccb2b28788"
PREP_SHA = "2756ed6970571c14271ca4821c63a24b7fb68ae05bfabf16f1f0788e74b6225e"
FEATURE_SHA = "80d15faec5359940b0993accac894bdb4b95f587b2f7265a5b95e4bed37ba292"
CONTRACT_SHA = "f074072944621b94eb83a28af76755562ba4bbf8083eb63bb3f34aa8e110b1a0"
ACTION_SHA = "3461b948695e67d6c2d3af0a8262da716ed3d0bac8ec0712cb419ab9d0671d15"
PROTOCOL_SHA = "64a482474723b2d9a9a3a34e419f1796df30bb2014971e8c2c796b929a91defd"
RAW_FIELDS = ["date", "instrument", "candidate", "list_state", "tradestatus", "is_st", "raw_valid",
              "adjustment_valid", "score_eligible", "buy_eligible", "sell_eligible", "limit_up", "limit_down",
              "open", "high", "low", "close", "volume", "amount", "factor", "hfq_open", "hfq_high",
              "hfq_low", "hfq_close", "source_observed_at", "historical_available_at"]
QUOTE_FIELDS = ["$open", "$close", "$factor", "$buy_block", "$sell_block", "$capacity"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(path, expected, pins):
    spec = expected if isinstance(expected, dict) else {"sha256": expected}
    if "bytes" in spec:
        require(path.stat().st_size == spec["bytes"], f"Unexpected size {path}")
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    require(actual == spec["sha256"], f"Unexpected source SHA256 {path}")
    pins[str(path)] = actual
    return path


def read_json(path):
    return json.loads(path.read_bytes())


def positive(value):
    return value is not None and math.isfinite(value) and value > 0


def available(row):
    if not (row["raw_valid"] and row["candidate"] and row["list_state"] == "LISTED" and row["tradestatus"] == "1"):
        return False
    if not all(positive(row[field]) for field in ("open", "high", "low", "close", "volume", "amount")):
        return False
    return row["low"] <= min(row["open"], row["close"]) and row["high"] >= max(row["open"], row["close"])


def adjusted_basis(row):
    if not (available(row) and row["adjustment_valid"] and positive(row["factor"])):
        return False
    for name in ("open", "high", "low", "close"):
        adjusted = row[f"hfq_{name}"]
        if not positive(adjusted) or abs(adjusted - row[name] * row["factor"]) > max(0.001, abs(adjusted) * 0.0002):
            return False
    return True


def check_quote(rows, index, quote):
    row = rows[index]
    valid = available(row)
    quantity = rows[index - 1]["volume"] * 0.01 if index > 0 and valid and available(rows[index - 1]) else 0.0
    factor_matches = quote["$factor"] == 1 if valid else pd.isna(quote["$factor"])
    require(factor_matches and quote["$capacity"] == float(np.float32(quantity)) and
            quote["$buy_block"] == float(not (valid and row["buy_eligible"])) and
            quote["$sell_block"] == float(not (valid and row["sell_eligible"])), f"Quote control mismatch {row['date']}")
    for name in ("open", "close"):
        value = quote[f"${name}"]
        match = value == float(np.float32(row[name])) if valid else pd.isna(value)
        require(match, f"RAW price projection mismatch {row['date']} {name}")


def dates_and_score_grid(preparation, manifest, pins):
    paths = {name: verify(preparation / f"component-preparation/{name}.parquet",
                          manifest["files"][f"component-preparation/{name}.parquet"], pins)
             for name in ("raw-labels", "label-endpoints")}
    masks = [("datetime", "in", [pd.Timestamp(day) for day in ANCHORS])]
    labels = pd.read_parquet(paths["raw-labels"], filters=masks)
    endpoints = pd.read_parquet(paths["label-endpoints"], filters=masks)
    require(labels.index.equals(endpoints.index) and labels.index.is_unique and
            labels.index.names == ["datetime", "instrument"], "Original score grid differs")
    require(pq.ParquetFile(paths["raw-labels"]).metadata.num_rows ==
            pq.ParquetFile(paths["label-endpoints"]).metadata.num_rows, "Full score grid lengths differ")
    return labels.join(endpoints, validate="one_to_one"), pq.ParquetFile(paths["raw-labels"]).metadata.num_rows


def date_clock(value, bound):
    return bool(value) and datetime.fromisoformat(value) <= datetime.fromisoformat(bound)


def money(value):
    return Decimal(str(value)).quantize(FEN, rounding=ROUND_HALF_UP)


def fee_band(schedule, day):
    matches = [band for band in schedule["bands"] if band["effective_from"] <= day <= band["effective_until"]]
    require(len(matches) == 1, f"Research fee schedule missing {day}")
    return matches[0]


def fee(notional, band, sell):
    amounts = [max(notional * Decimal(band["commission_rate"]), Decimal(band["minimum_commission_cny"])),
               notional * Decimal(band["additional_regulatory_rate"]), notional * Decimal(band["transfer_rate"])]
    if sell:
        amounts.append(notional * Decimal(band["sell_stamp_rate"]))
    return sum(money(value) for value in amounts)


def share_quote(price, band, maximum):
    shifted = money(price) * (1 + SLIP)
    shares = min(int(SLOT // shifted), maximum) // 100 * 100
    while shares >= 100:
        invested = shifted * shares
        with_fee = invested + fee(invested, band, False)
        if with_fee <= SLOT:
            return shares, with_fee
        shares -= 100
    return 0, Decimal(0)


def action_status(rows, start, end, events, references):
    if not all(adjusted_basis(rows[idx]) for idx in range(start - 1, end + 1)):
        return "INTERIOR_HALT_OR_SOURCE_BASIS_UNVERIFIED", [], []
    changes = [rows[idx]["date"] for idx in range(start, end + 1)
               if abs(rows[idx]["factor"] - rows[idx - 1]["factor"]) > 1e-8]
    entry, exit_ = rows[start]["date"], rows[end]["date"]
    relevant = [event for event in events if entry <= event["ex_session"] <= exit_
                or entry <= event["record_session"] < exit_]
    by_ex = defaultdict(set)
    for event in relevant:
        by_ex[event["ex_session"]].add(event["event_id"])
    uncovered = [day for day in changes if not by_ex[day] or frozenset(by_ex[day]) not in references]
    ids = sorted(event["event_id"] for event in relevant)
    if uncovered:
        return "FACTOR_TRANSITION_MISSING_EVENT_REFERENCE", uncovered, ids
    if relevant:
        return "EVENT_METADATA_PRESENT_REQUIRES_RIGHTS_REPLAY", [], ids
    return "CONTINUOUS_NO_OBSERVED_EVENT", [], []


def evaluate(code, day, split, h5_row, rows, quotes, dates, i, events, references, fees, gap):
    e, x = i + 1, i + 11
    entry, exit_ = dates[e], dates[x]
    prior, buy, sell = rows[i], rows[e], rows[x]
    for pos in range(i, x + 1):
        check_quote(rows, pos, quotes.iloc[pos])
    h5_valid = bool(pd.notna(h5_row.raw_label) and math.isfinite(h5_row.raw_label) and
                    pd.notna(h5_row.label_endpoint) and h5_row.label_endpoint == pd.Timestamp(dates[i + 6]) and
                    dates[i + 6] <= CUTOFF[split])
    scope = exit_ <= CUTOFF[split]
    result = {"date": day, "code": code, "segment": split, "entry": entry, "nominal_h10_exit": exit_,
              "orig_h5_scope_mature": h5_valid, "nominal_h10_scope": scope,
              "native_quote_rows_reconciled": x - i + 1,
              "exit_actual_source_observed_at": sell["source_observed_at"],
              "exit_historical_available_at": sell["historical_available_at"],
              "historical_window_times_verified": False,
              "prior_affordable": False, "buy_proxy_pass": False, "sell_proxy_pass": False,
              "strict_date_research_label": False, "known_no_buy_cash_proxy": False,
              "status": "OUTSIDE_SEGMENT_H10"}
    if not scope:
        return result
    cutoff_clock = CUTOFF[split] + "T23:59:59.999999+08:00"
    result["historical_window_times_verified"] = date_clock(prior["historical_available_at"], entry + "T09:30:00+08:00") and all(
        date_clock(rows[k]["historical_available_at"], cutoff_clock) for k in range(e, x + 1))
    buy_band, sell_band = fee_band(fees, entry), fee_band(fees, exit_)
    if not (prior["score_eligible"] and adjusted_basis(prior)):
        result["status"] = "PRIOR_ADMISSION_UNVERIFIED"
        return result
    planned, _ = share_quote(prior["close"], buy_band, 100_000_000)
    result.update(prior_affordable=planned > 0, qty_preopen=planned, prior_raw_close=prior["close"],
                  status="UNAFFORDABLE_PREOPEN")
    if not planned:
        return result
    buy_quote = quotes.iloc[e]
    if not available(buy) or not positive(buy["limit_up"]):
        result["status"] = "CONFIRMED_SUSPENDED_BUY" if buy["tradestatus"] == "0" else "BUY_SOURCE_OR_LIMIT_UNKNOWN"
        result["known_no_buy_cash_proxy"] = buy["tradestatus"] == "0"
        return result
    qty, spend = share_quote(buy["open"], buy_band, min(planned, int(buy_quote["$capacity"])))
    result.update(buy_open=buy["open"], buy_capacity=float(buy_quote["$capacity"]),
                  buy_open_upper_limit=buy["limit_up"], sell_open_lower_limit=sell["limit_down"],
                  qty_entry_proxy=qty)
    if buy_quote["$buy_block"] or money(buy["open"]) > money(prior["close"]) * (1 + gap) or not qty:
        result.update(status="BUY_PROXY_BLOCKED_OR_NO_LOT", known_no_buy_cash_proxy=True)
        return result
    result.update(buy_proxy_pass=True, buy_spend_cny=float(spend), status="SELL_SOURCE_OR_LIMIT_UNKNOWN")
    cause, missing, event_ids = action_status(rows, e, x, events, references)
    result.update(action_path=cause, unmatched_factor_dates=missing, window_bundle_event_ids=event_ids)
    if not available(sell) or not positive(sell["limit_down"]):
        if sell["tradestatus"] == "0":
            result["status"] = "CONFIRMED_SUSPENDED_H10_EXIT"
        return result
    sell_quote = quotes.iloc[x]
    result.update(sell_open=sell["open"], sell_capacity=float(sell_quote["$capacity"]))
    if sell_quote["$sell_block"] or sell_quote["$capacity"] < qty:
        result["status"] = "H10_EXIT_BLOCKED_OR_PARTIAL"
        return result
    result["sell_proxy_pass"] = True
    if cause != "CONTINUOUS_NO_OBSERVED_EVENT":
        result["status"] = cause
        return result
    sell_value = money(sell["open"]) * qty * (1 - SLIP)
    proceeds = sell_value - fee(sell_value, sell_band, True)
    result.update(sell_proceeds_cny=float(proceeds), h10_net_reference_return=float((proceeds - spend) / SLOT),
                  strict_date_research_label=True, status="NOMINAL_H10_NO_OBSERVED_EVENT_LABEL")
    return result


def summarize(rows):
    def both(row, flag):
        return bool(row["orig_h5_scope_mature"] and row[flag])

    date_valid = [row for row in rows if row["strict_date_research_label"] or row["known_no_buy_cash_proxy"]]
    counts = {"sample_rows": len(rows), "h5_mature": sum(row["orig_h5_scope_mature"] for row in rows),
              "nominal_h10_in_scope": sum(row["nominal_h10_scope"] for row in rows),
              "both_h5_mature_and_h10_in_scope": sum(both(row, "nominal_h10_scope") for row in rows),
              "both_h5_mature_and_preopen_affordable": sum(both(row, "prior_affordable") for row in rows),
              "both_h5_mature_and_buy_proxy": sum(both(row, "buy_proxy_pass") for row in rows),
              "both_h5_mature_and_sell_proxy": sum(both(row, "sell_proxy_pass") for row in rows),
              "common_continuous_no_event_proxy": sum(both(row, "strict_date_research_label") for row in rows),
              "common_cash_no_buy_proxy": sum(both(row, "known_no_buy_cash_proxy") for row in rows),
              "common_date_only_label_or_cash_proxy": sum(row["orig_h5_scope_mature"] for row in date_valid),
              "strict_historical_clock_and_common_label_proxy": sum(both(row, "historical_window_times_verified")
                                                                      for row in date_valid)}
    return {**counts, "common_continuous_no_event_proxy_fraction_all_sampled": counts["common_continuous_no_event_proxy"] / len(rows),
            "status_counts": dict(sorted(Counter(row["status"] for row in rows).items())),
            "action_path_counts": dict(sorted(Counter(row["action_path"] for row in rows if "action_path" in row).items()))}


def inspect(native, feature, protocol):
    pins = {}
    verify(protocol, PROTOCOL_SHA, pins)
    request = read_json(verify(native / "request.json", REQUEST_SHA, pins))
    require(request["preparation_sha256"] == PREP_SHA and request["corporate_actions"]["sha256"] == ACTION_SHA,
            "Original research source identity mismatch")
    preparation = Path(request["preparation_root"])
    manifest = read_json(verify(preparation / "market-preparation.json", PREP_SHA, pins))
    features = read_json(verify(feature / "features.json", FEATURE_SHA, pins))
    contract = read_json(verify(native / "S1/contract.json", CONTRACT_SHA, pins))
    action = read_json(verify(Path(request["corporate_actions"]["root"]) / "corporate-actions.json", ACTION_SHA, pins))
    dates = manifest["calendar"]
    require(dates == features["calendar"] and set(ANCHORS) <= set(dates), "Frozen preparation calendar differs")
    labs, full_keys = dates_and_score_grid(preparation, manifest, pins)
    require(features["common_score_rows"] == full_keys, "Feature and label key counts differ")
    projected_daily = pq.ParquetFile(preparation / "daily-inputs.parquet")
    require((preparation / "daily-inputs.parquet").stat().st_size == manifest["files"]["daily-inputs.parquet"]["bytes"],
            "Prepared daily file metadata size differs")
    references = {frozenset(row["event_ids"]) for row in action["references"]}
    events = defaultdict(list)
    for event in action["events"]:
        events[event["instrument"]].append(event)
    selected, cache = [], {}
    gap = Decimal(contract["max_buy_gap_fraction"])
    for day, split in ANCHORS.items():
        choices = labs.xs(pd.Timestamp(day), level="datetime")
        codes = sorted(choices.index, key=lambda code: sha256(f"h10-panel-next-v1|{day}|{code}".encode()).hexdigest())[:N_PER_DAY]
        require(len(codes) == N_PER_DAY, f"Too few scope members {day}")
        for code in codes:
            if code not in cache:
                vendor = code[:2].lower() + "." + code[2:]
                name, quote = f"daily/{vendor}.parquet", f"raw-quotes/{code}.parquet"
                source = verify(Path(manifest["source_root"]) / name, manifest["source_original_pins"][name], pins)
                prepared_quote = verify(preparation / quote, manifest["files"][quote], pins)
                raw = pq.read_table(source, columns=RAW_FIELDS).to_pylist()
                native_quotes = pd.read_parquet(prepared_quote, columns=QUOTE_FIELDS)
                require([row["date"] for row in raw] == dates and all(row["instrument"] == vendor for row in raw) and
                        native_quotes.index.equals(pd.DatetimeIndex(pd.to_datetime(dates), name="datetime")),
                        f"Calendar/grid mismatch in source {code}")
                cache[code] = raw, native_quotes
            row = evaluate(code, day, split, choices.loc[code], *cache[code], dates, dates.index(day),
                           events[code], references, contract["fees"], gap)
            selected.append(row)
    try:
        qlib_version = version("pyqlib")
    except PackageNotFoundError:
        qlib_version = None
    return {
        "mode": "READ_ONLY_SOURCE_SAMPLE_FIXED_ANCHORS", "actual_fit_count": 0, "new_account_paths": 0,
        "runtime_versions": {"qlib_distribution": qlib_version, "pandas": pd.__version__, "numpy": np.__version__},
        "full_scoring_keys": full_keys, "sample_dates": ANCHORS, "sample_codes_per_day": N_PER_DAY,
        "unique_verified_vendor_and_raw_quote_pairs": len(cache), "bundle_event_count": len(action["events"]),
        "prepared_daily_footer": {"columns": projected_daily.schema_arrow.names,
                                  "row_groups": projected_daily.metadata.num_row_groups,
                                  "rows": projected_daily.metadata.num_rows,
                                  "hash_from_manifest_values_not_read": manifest["files"]["daily-inputs.parquet"]["sha256"]},
        "total": summarize(selected),
        "by_segment": {s: summarize([row for row in selected if row["segment"] == s]) for s in CUTOFF},
        "rows": selected, "input_sha256": pins,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(inspect(args.native, args.features, args.protocol), indent=2, allow_nan=False))
