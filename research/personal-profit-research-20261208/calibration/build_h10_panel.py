"""Build a dated H10 research label on the original P3 scoring index without fitting."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from hashlib import file_digest, sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sample_h10_panel import (
    CONTRACT_SHA, FEATURE_SHA, FEN, PREP_SHA, QUOTE_FIELDS, RAW_FIELDS, REQUEST_SHA,
    SLIP, SLOT, read_json, require, verify,
)


EXPANDED_ACTION_SHA = "440219696022c34dbe53e04ce9bcdcd20e9d970516494e8fe33193b57388db0f"
LEGACY_H5_SHA = "6fa993cfe3d3156fd38b77a32af7ff2367dd822eb079b2203ed6e8a638e1b74b"
ACCEPTANCE_SHA = "75ea3bd5e82d775e4bb5f35a95859bc611fb726ea96bb80a289af92e3807df69"
NAT = np.iinfo(np.int64).min
STATES = (
    "OUTSIDE_OBSERVED_H10", "PRIOR_SOURCE_UNVERIFIED", "KNOWN_UNAFFORDABLE_PREOPEN",
    "KNOWN_ENTRY_SUSPENDED", "ENTRY_SOURCE_OR_LIMIT_UNKNOWN", "KNOWN_ENTRY_BUY_LIMIT",
    "KNOWN_ENTRY_GAP", "KNOWN_ENTRY_CAPACITY_OR_CASH", "EXIT_SOURCE_OR_LIMIT_UNKNOWN",
    "KNOWN_H10_EXIT_CONSTRAINED", "HOLDING_SOURCE_BASIS_UNKNOWN", "ACTION_EVIDENCE_REQUIRED",
    "ACTION_REFERENCE_CONFLICT", "SHARE_ENTITLEMENT_REQUIRES_NATIVE_REPLAY",
    "DIVIDEND_CREDIT_REQUIRES_LATER_ENDPOINT", "RAW_PRICE_AND_FEES_OBSERVED",
    "RAW_PRICE_FEES_AND_CASH_OBSERVED",
)
STATUS = {name: i for i, name in enumerate(STATES)}
ZERO_STATES = {"KNOWN_UNAFFORDABLE_PREOPEN", "KNOWN_ENTRY_SUSPENDED", "KNOWN_ENTRY_BUY_LIMIT",
               "KNOWN_ENTRY_GAP", "KNOWN_ENTRY_CAPACITY_OR_CASH"}
RAW_PROBE_COLUMNS = [*RAW_FIELDS, "preclose"]


def digest_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_cash_operator(path):
    spec = spec_from_file_location("h10_pinned_cash_audit", path)
    require(spec is not None and spec.loader is not None, "Cash operator source import failed")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    require(module.BUDGET == SLOT and module.SLIPPAGE == SLIP and callable(module.cash_entitlements),
            "Cash operator does not implement the frozen single slot")
    return module.cash_entitlements


class Fees:
    """Memoize the native per-band calculations on canonical RAW cent prices."""

    def __init__(self, descriptor, calendar, native_fees, *, slot_budget=SLOT):
        self.slot_budget = Decimal(slot_budget)
        self.calculate = native_fees.FeeSchedule(**{**descriptor, "bands": tuple(
            native_fees.FeeBand(**band) for band in descriptor["bands"])
        })
        self.affordable = native_fees.affordable_raw_shares
        self.band_examples = {i: band.effective_from for i, band in enumerate(self.calculate.bands)}
        self.band_by_day = {}
        for day in calendar:
            hits = [i for i, band in enumerate(self.calculate.bands) if band.effective_from <= day <= band.effective_until]
            require(len(hits) <= 1, "Overlapping historical fee bands")
            if hits:
                self.band_by_day[day] = hits[0]

    @lru_cache(maxsize=32768)
    def max_buy(self, ticks, band):
        price = Decimal(ticks) / 100
        return self.affordable(raw_limit=int(self.slot_budget / price), factor=1.0,
                               normalized_price=float(price * (1 + SLIP)), cash_limit=float(self.slot_budget),
                               fees=self.calculate, session=self.band_examples[band])

    @lru_cache(maxsize=65536)
    def net_leg(self, ticks, shares, band, direction):
        slippage = 1 + SLIP if direction == 1 else 1 - SLIP
        value = Decimal(ticks) * shares * slippage / 100
        fee = self.calculate.calculate(value, direction, self.band_examples[band])["total"]
        return value + fee if direction == 1 else value - fee


def number_column(source, name):
    return np.array(source[name], dtype=np.float64)


def bool_column(source, name):
    return np.array([item is True for item in source[name]], dtype=bool)


def raw_ticks(prices):
    values = np.where(np.isfinite(prices), prices, 0.0)
    cents = np.rint(values * 100).astype(np.int64)
    return np.where((values > 0) & (cents / 100 == values), cents, 0)


def utc_values(column):
    if not any(column):
        return np.full(len(column), NAT, dtype=np.int64)
    for value in column:
        if value is not None:
            require(pd.Timestamp(value).tzinfo is not None, "Source arrival timestamp has no timezone")
    return pd.to_datetime(column, utc=True, format="mixed").as_unit("ns").asi8


def projection(source):
    prices = {name: number_column(source, name) for name in ("open", "high", "low", "close", "volume", "amount", "factor")}
    opening, close, high, low = (prices[name] for name in ("open", "close", "high", "low"))
    trade = np.asarray(source["tradestatus"], dtype=object)
    listed = np.asarray(source["list_state"], dtype=object) == "LISTED"
    quoted = (bool_column(source, "raw_valid") & bool_column(source, "candidate") & listed & (trade == "1"))
    for key in ("open", "high", "low", "close", "volume", "amount"):
        quoted &= np.isfinite(prices[key]) & (prices[key] > 0)
    quoted &= (low <= np.minimum(opening, close)) & (high >= np.maximum(opening, close))
    earlier = np.r_[False, quoted[:-1]]
    capacity = np.where(quoted & earlier, np.r_[0.0, prices["volume"][:-1]] * .01, 0.0).astype("float32").astype("float64")
    factor = prices["factor"]
    basis = quoted & bool_column(source, "adjustment_valid") & np.isfinite(factor) & (factor > 0)
    for name in ("open", "high", "low", "close"):
        hfq = number_column(source, "hfq_" + name)
        basis &= np.isfinite(hfq) & (hfq > 0) & (np.abs(hfq - prices[name] * factor) <= np.maximum(.001, np.abs(hfq) * .0002))
    upper = number_column(source, "limit_up")
    lower = number_column(source, "limit_down")
    return {"prices": prices, "basis": basis, "quoted": quoted, "listed": listed, "trade": trade,
            "buy_block": ~(quoted & bool_column(source, "buy_eligible")),
            "sell_block": ~(quoted & bool_column(source, "sell_eligible")), "capacity": capacity,
            "open_ticks": raw_ticks(opening), "close_ticks": raw_ticks(close),
            "upper": upper, "has_upper": np.isfinite(upper) & (upper > 0),
            "has_lower": np.isfinite(lower) & (lower > 0),
            "is_st": np.asarray(source["is_st"], dtype=object) == "1",
            "score_eligible": bool_column(source, "score_eligible"),
            "known_at": utc_values(source["historical_available_at"]), "observed_at": utc_values(source["source_observed_at"])}


def reconcile_native(raw, frozen, calendar_index):
    require(frozen.index.equals(calendar_index), "Unexpected prepared quote clock")
    for field in ("open", "close"):
        expected = np.where(raw["quoted"], raw["prices"][field], np.nan).astype("float32").astype("float64")
        require(np.array_equal(frozen["$" + field].to_numpy(), expected, equal_nan=True), f"RAW projection mismatch {field}")
    require(np.array_equal(frozen["$factor"].to_numpy(), np.where(raw["quoted"], 1.0, np.nan), equal_nan=True),
            "Native factor1 coverage differs")
    for field in ("buy_block", "sell_block", "capacity"):
        require(np.array_equal(frozen["$" + field].to_numpy(), raw[field]), f"Native capacity or restriction mismatch {field}")


def prepare_events(events, references, calendar, offsets, source, raw):
    """Reproduce the ex-date RAW reference; positive entitlements stay in v3."""
    groups = defaultdict(list)
    for event in events:
        groups[event.ex_session].append(event)
    event_positions = {}
    for day, group in groups.items():
        pos = offsets[day]
        ids = frozenset(event.event_id for event in group)
        reference = references.get(ids)
        prior_ticks = raw["close_ticks"][pos - 1] if pos > 0 else 0
        status = None
        if any(event.action_type != "CASH_DIVIDEND" for event in group):
            status = "SHARE_ENTITLEMENT_REQUIRES_NATIVE_REPLAY"
        elif reference is None or not prior_ticks or not raw["basis"][pos - 1]:
            status = "ACTION_EVIDENCE_REQUIRED"
        elif any(event.record_session != calendar[pos - 1] for event in group):
            status = "ACTION_REFERENCE_CONFLICT"
        else:
            expected = ((Decimal(int(prior_ticks)) / 100 - Decimal(reference["cash_per_total_issued_share"])) /
                        Decimal(reference["share_multiplier"])).quantize(FEN, rounding=ROUND_HALF_UP)
            actual = source["preclose"][pos]
            if actual is None or not math.isfinite(actual) or Decimal(str(actual)) != expected:
                status = "ACTION_REFERENCE_CONFLICT"
        event_positions[pos] = (status, group)
    return event_positions


def record_times(raw, start, last, earned, known=True):
    observations = raw["observed_at"][start:last + 1]
    observed = int(observations[observations != NAT].max()) if np.any(observations != NAT) else NAT
    known_values = raw["known_at"][start:last + 1]
    available = int(known_values.max()) if known and np.all(known_values != NAT) and not earned else NAT
    for event in earned:
        receipt = getattr(event, "system_observed_at", None)
        if receipt:
            observed = max(observed, int(pd.Timestamp(receipt).value))
    return available, observed


def write_outcome(buf, row, state, endpoint=-1, net=None, credit=0.0, known_at=NAT, observed_at=NAT):
    buf["state"][row] = STATUS[state]
    buf["endpoint"][row] = endpoint
    buf["known_at"][row] = known_at
    buf["observed_at"][row] = observed_at
    if net is not None:
        buf["label"][row] = net
        buf["cash_entitlement"][row] = credit


def zero_cash(buf, row, state, raw, signal, checked, exit_):
    known, observed = record_times(raw, signal, checked, ())
    write_outcome(buf, row, state, exit_, 0.0, known_at=known, observed_at=observed)


def evaluate_code(positions, signal_offsets, calendar, raw, fee, max_gap, event_days, cash_entitlements, buf,
                  *, holding_sessions=10):
    basis = raw["basis"]
    missing = np.r_[0, np.cumsum(~basis)]
    factor = raw["prices"]["factor"]
    changes = np.flatnonzero(np.r_[False, basis[1:] & basis[:-1] & (np.abs(np.diff(factor)) > 1e-8)])
    change_set = set(changes.tolist())
    unresolved = np.zeros(len(calendar), dtype=bool)
    for pos in change_set - event_days.keys():
        unresolved[pos] = True
    unknown_factor = np.r_[0, np.cumsum(unresolved)]
    max_gap_bps = int(max_gap * 10000)
    for row, signal in zip(positions, signal_offsets, strict=True):
        entry, exit_ = int(signal) + 1, int(signal) + 1 + holding_sessions
        signal = int(signal)
        if entry < len(calendar):
            buf["entry"][row] = entry
        if exit_ >= len(calendar):
            continue
        buf["planned_exit"][row] = exit_
        entry_day, exit_day = calendar[entry], calendar[exit_]
        entry_band = fee.band_by_day.get(entry_day)
        exit_band = fee.band_by_day.get(exit_day)
        require(entry_band is not None and exit_band is not None, "Fee band is unavailable on a scored path")

        prior_ticks = int(raw["close_ticks"][signal])
        if not basis[signal] or not raw["score_eligible"][signal] or not prior_ticks:
            write_outcome(buf, row, "PRIOR_SOURCE_UNVERIFIED")
            continue
        planned = fee.max_buy(prior_ticks, entry_band)
        buf["planned_shares"][row] = planned
        if not planned:
            zero_cash(buf, row, "KNOWN_UNAFFORDABLE_PREOPEN", raw, signal, signal, exit_)
            continue
        if raw["trade"][entry] == "0" and raw["listed"][entry]:
            zero_cash(buf, row, "KNOWN_ENTRY_SUSPENDED", raw, signal, entry, exit_)
            continue
        buy_ticks = int(raw["open_ticks"][entry])
        if not (raw["quoted"][entry] and raw["has_upper"][entry] and buy_ticks):
            write_outcome(buf, row, "ENTRY_SOURCE_OR_LIMIT_UNKNOWN")
            continue
        if raw["buy_block"][entry]:
            if raw["is_st"][entry] or raw["prices"]["open"][entry] >= raw["upper"][entry] - .005:
                zero_cash(buf, row, "KNOWN_ENTRY_BUY_LIMIT", raw, signal, entry, exit_)
            else:
                write_outcome(buf, row, "ENTRY_SOURCE_OR_LIMIT_UNKNOWN")
            continue
        if buy_ticks * 10000 > prior_ticks * (10000 + max_gap_bps):
            zero_cash(buf, row, "KNOWN_ENTRY_GAP", raw, signal, entry, exit_)
            continue
        shares = min(planned, fee.max_buy(buy_ticks, entry_band), int(raw["capacity"][entry])) // 100 * 100
        if not shares:
            zero_cash(buf, row, "KNOWN_ENTRY_CAPACITY_OR_CASH", raw, signal, entry, exit_)
            continue
        buf["entered_shares"][row] = shares
        if raw["trade"][exit_] == "0" and raw["listed"][exit_]:
            write_outcome(buf, row, "KNOWN_H10_EXIT_CONSTRAINED")
            continue
        sell_ticks = int(raw["open_ticks"][exit_])
        if not (raw["quoted"][exit_] and raw["has_lower"][exit_] and sell_ticks):
            write_outcome(buf, row, "EXIT_SOURCE_OR_LIMIT_UNKNOWN")
            continue
        if raw["sell_block"][exit_] or raw["capacity"][exit_] < shares:
            write_outcome(buf, row, "KNOWN_H10_EXIT_CONSTRAINED")
            continue
        if missing[exit_ + 1] != missing[signal]:
            write_outcome(buf, row, "HOLDING_SOURCE_BASIS_UNKNOWN")
            continue
        if unknown_factor[exit_ + 1] != unknown_factor[entry]:
            write_outcome(buf, row, "ACTION_EVIDENCE_REQUIRED")
            continue

        lines = []
        window_events = []
        for pos, (problem, events) in event_days.items():
            if not entry <= pos <= exit_:
                continue
            if problem is not None:
                write_outcome(buf, row, problem)
                break
            window_events.extend(events)
        else:
            if window_events:
                changed_sessions = [calendar[pos] for pos in range(entry, exit_ + 1) if pos in change_set]
                entitlement = cash_entitlements(window_events, changed_sessions, entry_day, exit_day, shares)
                if "state" in entitlement:
                    due = entitlement.get("endpoint")
                    endpoint = calendar.index(due) if due in calendar else -1
                    if entitlement["state"] == "DIVIDEND_CREDIT_REQUIRES_LATER_ENDPOINT":
                        buf["exit"][row] = exit_
                    write_outcome(buf, row, entitlement["state"], endpoint)
                    continue
                lines = entitlement["cash_entitlements"]
            net_cash = sum((Decimal(item["cash_net_cny"]) for item in lines), Decimal(0))
            spent = fee.net_leg(buy_ticks, shares, entry_band, 1)
            received = fee.net_leg(sell_ticks, shares, exit_band, 0)
            require(spent <= fee.slot_budget, "Native historical fee made a clipped buy exceed its budget")
            state = "RAW_PRICE_FEES_AND_CASH_OBSERVED" if lines else "RAW_PRICE_AND_FEES_OBSERVED"
            known, observed = record_times(raw, signal, exit_, window_events)
            buf["exit"][row] = exit_
            write_outcome(buf, row, state, exit_, float((received - spent + net_cash) / fee.slot_budget),
                          float(net_cash), known_at=known, observed_at=observed)


def calendar_positions(array, calendar_values):
    result = np.full(len(array), np.datetime64("NaT"), dtype="datetime64[ns]")
    mask = array >= 0
    result[mask] = calendar_values[array[mask]]
    return result


def new_buffers(size):
    return {"label": np.full(size, np.nan), "cash_entitlement": np.full(size, np.nan),
            "state": np.full(size, STATUS["OUTSIDE_OBSERVED_H10"], dtype=np.int8),
            **{k: np.full(size, -1, dtype=np.int32) for k in ("entry", "planned_exit", "exit", "endpoint")},
            **{k: np.zeros(size, dtype=np.int32) for k in ("planned_shares", "entered_shares")},
            **{k: np.full(size, NAT, dtype=np.int64) for k in ("known_at", "observed_at")}}


def coverage(output, original):
    keys_date = output.index.get_level_values("datetime")
    legacy = np.isfinite(original["raw_label"].to_numpy()) & original["label_endpoint"].notna().to_numpy()
    new = np.isfinite(output["raw_label"].to_numpy()) & output["label_endpoint"].notna().to_numpy()
    known = output["label_available_at"].notna().to_numpy()
    zero = output["state"].isin(ZERO_STATES).to_numpy()
    require(np.all((~zero) | new) and np.all(output.loc[zero, "raw_label"] == 0), "Certified zero state did not stay cash")

    def stat(scope):
        return {"score_rows": int(np.sum(scope)), "h5_observed": int(np.sum(scope & legacy)),
                "h10_observed": int(np.sum(scope & new)), "dated_common": int(np.sum(scope & legacy & new)),
                "h10_known_at_on_dated_common": int(np.sum(scope & legacy & new & known)),
                "cash_zero_rows": int(np.sum(scope & zero)), "state_counts": dict(Counter(output.loc[scope, "state"]))}

    year = keys_date.year.to_numpy()
    quarter = keys_date.quarter.to_numpy()
    return {"whole_window_before_fold_specific_purge": stat(np.ones(len(output), dtype=bool)),
            "grouped_by_signal_quarter": {f"{y}Q{q}": stat((year == y) & (quarter == q))
                                          for y, q in sorted(set(zip(year.tolist(), quarter.tolist())))}}


def load_inputs(args):
    pins = {}
    native = args.native.resolve()
    request = read_json(verify(native / "request.json", REQUEST_SHA, pins))
    accepted = read_json(verify(native / "acceptance.json", ACCEPTANCE_SHA, pins))
    require(accepted["state"] == "COMPLETED" and accepted["model_id"] == "M4" and
            not accepted["live_trading_enabled"] and not accepted["broker_orders_enabled"], "Expected original offline M4")
    prep = Path(request["preparation_root"]).resolve()
    require(request["preparation_sha256"] == PREP_SHA, "Different actual original preparation identity")
    manifest = read_json(verify(prep / "market-preparation.json", PREP_SHA, pins))
    features = read_json(verify(args.features.resolve() / "features.json", FEATURE_SHA, pins))
    contract = read_json(verify(native / "S1/contract.json", CONTRACT_SHA, pins))
    dates = manifest["calendar"]
    require(dates == features["calendar"] and dates == sorted(set(dates)), "Original calendar differs")
    require(features["files"]["labels.parquet"] == LEGACY_H5_SHA, "Original saved H5 label identity mismatch")
    label_path = verify(args.features.resolve() / "labels.parquet", LEGACY_H5_SHA, pins)
    original = pd.read_parquet(label_path, columns=["raw_label", "label_endpoint"])
    require(len(original) == features["common_score_rows"] and original.index.is_unique and
            original.index.is_monotonic_increasing and original.index.names == ["datetime", "instrument"],
            "Original saved feature/label index differs")
    require(args.action_sha256 == EXPANDED_ACTION_SHA, "Expected the accepted 49-action snapshot identity")
    action_path = verify(args.actions.resolve(), args.action_sha256, pins)
    fee_path = args.fees_source.resolve()
    require(fee_path.parts[-4:] == ("qtrade", "research", "personal", "fees.py"), "Expected the approved fees module path")
    sys.path.insert(0, str(fee_path.parents[3]))
    from qtrade.research.personal import fees as native_fees
    from qtrade.research.personal import corporate_actions as action_module
    from qtrade.research.library_models import _index_hash

    require(Path(native_fees.__file__).resolve() == fee_path, "Imported native fee module path differs")
    require(_index_hash(original.index) == features["score_index_sha256"], "Original scoring index hash differs")
    actions = action_module.ActionEvidence(action_path.parent, args.action_sha256, dates)
    require(len(actions.events) == 49 and len(actions.references) == 49, "Expanded actions/ref counts differ")
    operator_path = args.cash_source.resolve()
    for source in (fee_path, Path(action_module.__file__).resolve(), operator_path, Path(__file__).resolve(),
                   Path(__file__).with_name("sample_h10_panel.py").resolve()):
        pins[str(source)] = digest_file(source)
    cash_operator = load_cash_operator(operator_path)
    protected = (native, prep, Path(manifest["source_root"]).resolve(), args.features.resolve(), action_path.parent,
                 fee_path.parents[3])
    require(not any(args.output.resolve().is_relative_to(parent) for parent in protected),
            "Output must be outside all verified inputs")
    return pins, prep, manifest, features, original, contract, dates, actions, cash_operator, native_fees, _index_hash


def build(args):
    started = monotonic()
    pins, prep, manifest, features, original, contract, calendar, actions, cash, native_fees, index_hash = load_inputs(args)
    out_dir = args.output.resolve()
    require(not out_dir.exists(), "Output must be a fresh independent directory")
    fee = Fees(contract["fees"], calendar, native_fees)
    multiplier = Decimal(contract["max_buy_gap_fraction"])
    require(multiplier == Decimal("0.10"), "Changed historical entry gap limit")
    calendar_index = pd.DatetimeIndex(pd.to_datetime(calendar), name="datetime")
    offsets = {day: i for i, day in enumerate(calendar)}
    events = defaultdict(list)
    for event in actions.events:
        events[event.instrument].append(event)
    references = {frozenset(item["event_ids"]): item for item in actions.references}
    instruments = sorted(set(original.index.get_level_values("instrument")))
    if args.limit_codes:
        require(args.limit_codes in (32, 64), "An optional smoke scope is 32 or 64 ordered instruments")
        instruments = instruments[:args.limit_codes]
        original = original.loc[original.index.get_level_values("instrument").isin(instruments)]
    source_root = Path(manifest["source_root"])
    positions = original.groupby(level="instrument", sort=True).indices
    days = calendar_index.get_indexer(original.index.get_level_values("datetime"))
    require(np.all(days >= 0), "Scoring key calendar mismatch")
    buf = new_buffers(len(original))
    # Cross-check native equivalent projections on deterministic full shards. A smoke
    # checks every instrument it covers. Full scope also includes the action symbols.
    crosscheck = set(instruments if args.limit_codes else sorted(instruments, key=lambda code: sha256(
        f"h10-full-raw-probe|{code}".encode()).hexdigest())[:64]) | set(events)
    checked = []
    for n, code in enumerate(instruments, 1):
        vendor = code[:2].lower() + "." + code[2:]
        source_name, raw_name = f"daily/{vendor}.parquet", f"raw-quotes/{code}.parquet"
        file = verify(source_root / source_name, manifest["source_original_pins"][source_name], pins)
        src = pq.read_table(file, columns=RAW_PROBE_COLUMNS).to_pydict()
        require(src["date"] == calendar and all(item == vendor for item in src["instrument"]),
                f"Incomplete original vendor calendar/grid for {code}")
        data = projection(src)
        if code in crosscheck:
            native_path = verify(prep / raw_name, manifest["files"][raw_name], pins)
            reconcile_native(data, pd.read_parquet(native_path, columns=QUOTE_FIELDS), calendar_index)
            checked.append(code)
        event_days = prepare_events(events[code], references, calendar, offsets, src, data)
        evaluate_code(positions[code], days[positions[code]], calendar, data, fee, multiplier, event_days, cash, buf)
        if n % 200 == 0:
            print(f"verified_instruments={n}/{len(instruments)}", file=sys.stderr, flush=True)
    actions.verify_unchanged()

    calendar_values = calendar_index.to_numpy(dtype="datetime64[ns]")
    result = pd.DataFrame({"raw_label": buf["label"], "label_endpoint": calendar_positions(buf["endpoint"], calendar_values),
                           "state": pd.Categorical.from_codes(buf["state"], STATES),
                           **{name: calendar_positions(buf[key], calendar_values) for name, key in (
                               ("entry_session", "entry"), ("planned_exit_session", "planned_exit"), ("exit_session", "exit"))},
                           "label_available_at": pd.to_datetime(buf["known_at"], utc=True),
                           "source_observed_at": pd.to_datetime(buf["observed_at"], utc=True),
                           "planned_raw_shares": buf["planned_shares"], "entry_proxy_raw_shares": buf["entered_shares"],
                           "net_cash_entitlement_cny": buf["cash_entitlement"]}, index=original.index)
    require(result.index.equals(original.index), "Generated label grid differs from its corresponding original keys")
    input_key_hash = index_hash(result.index)
    require(args.limit_codes or input_key_hash == features["score_index_sha256"], "Full output key order differs")
    stats = coverage(result, original)
    out_dir.mkdir(parents=True, exist_ok=False)
    labels_path = out_dir / "labels.parquet"
    result.to_parquet(labels_path, compression="zstd")
    restored = pd.read_parquet(labels_path, columns=["raw_label", "label_endpoint", "state"])
    require(restored.index.equals(original.index) and restored.equals(result[restored.columns]), "Written label parquet did not round-trip")
    receipt = {"state": "COMPLETED_RESEARCH_LABEL_GENERATION", "scope": "SMOKE_CODE_PREFIX" if args.limit_codes else "FULL_SCORE_INDEX",
               "score_rows": len(result), "source_score_rows": features["common_score_rows"],
               "score_index_sha256": input_key_hash, "source_score_index_sha256": features["score_index_sha256"],
               "covered_instruments": len(instruments), "native_raw_shards_crosschecked": checked,
               "labels_sha256": digest_file(labels_path), "labels_bytes": labels_path.stat().st_size,
               "action_bundle_events": len(actions.events), "action_bundle_sha256": args.action_sha256,
               "measurement": "DATE_ONLY_OBSERVED_RAW_FIXED_2500_CNY_T_PLUS_1_OPEN_THROUGH_H10_EXIT_OPEN",
               "cash_zero_state_maturity": "NOMINAL_H10_WITHIN_FROZEN_OBSERVED_CALENDAR",
               "unpaid_cash_or_share_events": "NULL_WITH_REASON",
               "source_observed_at_basis": "LATEST_PRESENT_HISTORICAL_COLLECTION_RECEIPT_AND_ACTION_CAPTURE_NOT_PIT",
               "strict_pit_certified": False, "market_fit_count": 0, "account_paths_started": 0,
               "live_trading_enabled": False, "broker_orders_enabled": False, "online_auto_retraining": False,
               "coverage": stats, "input_sha256": pins}
    with (out_dir / "result.json").open("x", encoding="utf8") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"scope": receipt["scope"], "rows": len(result), "code_count": len(instruments),
                      "seconds": round(monotonic() - started, 2), "coverage": stats["whole_window_before_fold_specific_purge"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("native", "features", "actions", "fees-source", "cash-source", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--action-sha256", required=True)
    parser.add_argument("--limit-codes", type=int, choices=[32, 64])
    args = parser.parse_args()
    require(os.environ.get("LIVE_TRADING_ENABLED", "false") == "false", "Expected offline research only")
    build(args)


if __name__ == "__main__":
    main()
