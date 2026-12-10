"""Evidence-bound import of a shared PAPER close.

Reuse the existing stock row validator, materializer, release pointer, and
consumers. All input captures are pinned and the original BaoStock history is
only read. Derived adjusted prices retain the original per-asset basis.
"""
from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from functools import partial
from hashlib import sha256
from pathlib import Path

from qtrade.research import dynamic_pool as pool
from qtrade.research.personal.fees import require
from qtrade.research.personal_p3_paper import account_config
from qtrade.research.personal_source_observations import publish_once

SESSION = "2026-11-30"
ANCHOR = "2026-11-27"
ANCHOR_PIN = "e163000437ec559bc764c31fb659c076bc29db40cab898520f9faf695b80c484"
ANCHOR_ETF_PIN = "a905528c80ebbb2cd4d76bb4393081968013596b6ab92a2bb63c59c1c8de9430"
ANCHOR_FOLDER = "1701c8f7ca534d958668f9c692de16dd"
ANCHOR_STATE_PIN = "c7ed1730356341df5fefde61bb80d3cd5704310208e2565c666354aab72ec08c"
INPUT_SCHEMA = "qtrade.personal-external-close-input.v1"
DAILY_INPUT_SCHEMA = "qtrade.personal-external-close-input.v2"
ETF = "sh.510300"
RESUMED = "sh.603398"
RESUMED_PIN = "9b1401946365e788a1ee17290823028012b2b7c603952a5e78e75883b356dfec"
PRICES = ("open", "high", "low", "close", "preclose")
FACTORS_CHANGED = {"sh.600057", "sh.603187", "sz.000333", "sz.002966"}


@dataclass(frozen=True)
class CloseWindow:
    session: str
    anchor: str
    anchor_manifest_pin: str
    anchor_benchmark_pin: str
    previous_raw: int
    stock_raw: int
    stock_adjusted: int
    factor_changes: frozenset[str]
    legacy: bool = False

    @property
    def anchor_csv_name(self):
        return "anchor-" + self.anchor.replace("-", "") + ".csv"


LEGACY_WINDOW = CloseWindow(
    SESSION, ANCHOR, ANCHOR_PIN, ANCHOR_ETF_PIN, 2602, 2603, 2599, frozenset(FACTORS_CHANGED),
    legacy=True,
)


def _sha(data):
    return sha256(data).hexdigest()


def _instant(value):
    value = datetime.fromisoformat(value)
    require(value.tzinfo is not None, "PERSONAL_ALTERNATE_AWARE_CLOCK")
    return value


def _day_code(code):
    return code[3:] + "." + code[:2].upper()


def _compact(code):
    return code.replace(".", "").upper()


def _dec(value):
    number = Decimal(str(value))
    require(number.is_finite(), "PERSONAL_ALTERNATE_FINITE_DECIMAL")
    return number


def _fixed(value):
    return format(value, "f")


def _file(root, name, expected):
    path = root / name
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root),
            "PERSONAL_ALTERNATE_INPUT_PATH")
    data = path.read_bytes()
    require(_sha(data) == expected, "PERSONAL_ALTERNATE_INPUT_PIN")
    return data


def _input(reference):
    location = Path(reference["path"]).resolve()
    root = location.parent
    manifest = json.loads(_file(root, location.name, reference["sha256"]))
    schema = manifest["schema_version"]
    require(schema in {INPUT_SCHEMA, DAILY_INPUT_SCHEMA}
            and manifest["live_trading_enabled"] is False
            and manifest["broker_orders_enabled"] is False, "PERSONAL_ALTERNATE_INPUT_MANIFEST")
    if schema == INPUT_SCHEMA:
        require(manifest["session"] == SESSION and manifest["anchor_manifest_sha256"] == ANCHOR_PIN,
                "PERSONAL_ALTERNATE_LEGACY_INPUT")
        return root, manifest, LEGACY_WINDOW
    session, anchor = manifest["session"], manifest["anchor_session"]
    require(date.fromisoformat(anchor).isoformat() == anchor
            and date.fromisoformat(session).isoformat() == session and anchor < session,
            "PERSONAL_ALTERNATE_INPUT_SESSION")
    manifest_pin, benchmark_pin = manifest["anchor_manifest_sha256"], manifest["anchor_benchmark_sha256"]
    require(all(re.fullmatch(r"[0-9a-f]{64}", pin) for pin in (manifest_pin, benchmark_pin)),
            "PERSONAL_ALTERNATE_INPUT_ANCHOR_PINS")
    previous, raw, adjusted = (manifest[key] for key in (
        "expected_prior_stock_raw", "expected_stock_raw", "expected_stock_adjusted"))
    require(all(type(count) is int and count > 0 for count in (previous, raw, adjusted))
            and adjusted <= raw, "PERSONAL_ALTERNATE_INPUT_EXPECTED_COVERAGE")
    changes = manifest["factor_changed_instruments"]
    required = manifest["required_observed_instruments"]
    require(type(changes) is list and type(required) is list and ETF in required
            and all(re.fullmatch(r"(?:sh|sz)\.[0-9]{6}", code) for code in (*changes, *required))
            and len(changes) == len(set(changes)) and len(required) == len(set(required)),
            "PERSONAL_ALTERNATE_INPUT_INSTRUMENTS")
    return root, manifest, CloseWindow(
        session, anchor, manifest_pin, benchmark_pin, previous, raw, adjusted, frozenset(changes))


def _csv(data, expected_day, required):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    fields = reader.fieldnames or []
    require(len(fields) == len(set(fields)) and {"symbol", "trade_date", *required} <= set(fields),
            "PERSONAL_ALTERNATE_CSV_FIELDS")
    rows = {}
    for row in reader:
        symbol = row["symbol"]
        require(re.fullmatch(r"\d{6}\.(?:SH|SZ|BJ)", symbol) is not None
                and row["trade_date"] == expected_day.replace("-", "") and symbol not in rows
                and None not in row, "PERSONAL_ALTERNATE_CSV_IDENTITY")
        rows[symbol] = row
    require(bool(rows), "PERSONAL_ALTERNATE_CSV_NONEMPTY")
    return rows


def _money(root, pins, kind, day, now):
    stem = "money-tree/" + kind + "-" + day.replace("-", "")
    meta = json.loads(_file(root, stem + ".json", pins[stem + ".json"]))
    expected_url = "https://money-tree.eyunzhu.com/" + kind + "/date/" + day.replace("-", "") + ".csv"
    clock = _instant(meta["observed_at"])
    require(meta["url"] == expected_url and meta["sha256"] == pins[stem + ".csv"]
            and _instant(day + "T16:30:00+08:00") <= clock <= now,
            "PERSONAL_ALTERNATE_MONEY_TREE_CAPTURE")
    required = ("open", "high", "low", "close", "pre_close", "vol", "amount") \
        if kind == "daily_kline" else ("adj_factor",)
    return _csv(_file(root, stem + ".csv", pins[stem + ".csv"]), day, required), clock


def _prices(row, *, money=False):
    return {name: _dec(row["pre_close" if money and name == "preclose" else name]) for name in PRICES}


def _raw_bar(row, *, money=False):
    values = _prices(row, money=money)
    volume = _dec(row["vol"]) * 100 if money else _dec(row["volume"])
    amount = _dec(row["amount"]) * 1000 if money else _dec(row["amount_cny"])
    require(volume == volume.to_integral_value() and values["preclose"] > 0
            and pool.valid_bar({**values, "volume": volume, "amount": amount}),
            "PERSONAL_ALTERNATE_OHLCV")
    return {**values, "volume": volume, "amount": amount}


def _observation(code, raw, st, time, pin, *, basis, factor=None, window=LEGACY_WINDOW):
    flag = "3" if factor is None else "1"
    values = {name: _fixed(value * factor if factor is not None and name in PRICES else value)
              for name, value in raw.items()}
    return {
        "schema_version": pool.ALTERNATE_DAILY_OBSERVATION,
        "request": {"code": code, "fields": pool.FIELDS, "start_date": window.session,
                    "end_date": window.session, "frequency": "d", "adjustflag": flag},
        "body_complete": True, "observed_at": time.isoformat(),
        "historical_available_at": None, "historical_pit_certified": False,
        "source_basis": basis, "input_manifest_sha256": pin,
        "anchor_manifest_sha256": window.anchor_manifest_pin,
        "rows": [{"date": window.session, "code": code, **values, "adjustflag": flag,
                  "tradestatus": "1", "isST": st}],
    }


def _check_previous(daily_root, bootstrap, previous, window):
    state = json.loads((daily_root / "state.json").read_bytes())
    require(state["last_session"] == window.anchor, "PERSONAL_ALTERNATE_CONTINUOUS_PREFIX")
    selected = Path(next(iter(state["history_files"].values()))).parent.parent.resolve()
    require(selected.parent == daily_root / "snapshots" / window.anchor,
            "PERSONAL_ALTERNATE_ANCHOR_PATH")
    published_pin = ANCHOR_STATE_PIN if window.legacy else window.anchor_manifest_pin
    manifest = json.loads(_file(selected, "manifest.json", published_pin))
    if window.legacy:
        original = selected.parent / ANCHOR_FOLDER
        initial = json.loads(_file(original, "manifest.json", window.anchor_manifest_pin))
        require({key: value for key, value in initial.items() if key != "observed_at"}
                == {key: value for key, value in manifest.items() if key != "observed_at"},
                "PERSONAL_ALTERNATE_PUBLISHED_ANCHOR_EQUIVALENCE")
        _file(original, "benchmark-observation.json", window.anchor_benchmark_pin)
    require(manifest["sessions"][-1] == window.anchor
            and manifest["base_source_contract_sha256"] == bootstrap["base_contract_sha256"]
            and set(manifest["daily_files"]) == {_compact(code) for code in bootstrap["instruments"]},
            "PERSONAL_ALTERNATE_ANCHOR_SCOPE")
    import pandas as pd

    anchors = {}
    for compact, name in manifest["daily_files"].items():
        data = _file(selected, name, manifest["files"][name]["sha256"])
        require(len(data) == manifest["files"][name]["bytes"], "PERSONAL_ALTERNATE_ANCHOR_SIZE")
        latest = pd.read_parquet(io.BytesIO(data)).iloc[-1].to_dict()
        require(latest["date"] == window.anchor, "PERSONAL_ALTERNATE_ANCHOR_DAY")
        if not latest["raw_valid"]:
            continue
        code = latest["instrument"]
        old = previous[_day_code(code)]
        raw = _raw_bar(old, money=True)
        require(all(raw[name] == _dec(latest[name]) for name in (*PRICES, "volume"))
                and abs(raw["amount"] - _dec(latest["amount"])) <= Decimal("0.51"),
                "PERSONAL_ALTERNATE_ANCHOR_RAW_EQUIVALENCE")
        anchors[code] = latest
    observed = json.loads(_file(selected, "benchmark-observation.json", window.anchor_benchmark_pin))
    require(observed["state"] == "OBSERVED" and observed["instrument"] == ETF
            and observed["session"] == window.anchor,
            "PERSONAL_ALTERNATE_ANCHOR_ETF")
    retained = {
        group: next(row for row in observed["observations"][group]["rows"] if row["date"] == window.anchor)
        for group in ("raw", "hfq")
    }
    if not window.legacy:
        return anchors, retained, None
    anchor_path = daily_root / "collection" / ANCHOR
    resumed = json.loads(_file(anchor_path, RESUMED + ".json", RESUMED_PIN))
    require(resumed["state"] == "OBSERVED" and resumed["session"] == ANCHOR,
            "PERSONAL_ALTERNATE_RESUMED_STOCK_ANCHOR")
    resume_rows = {
        basis: pool._source_rows(resumed["observations"][basis], code=RESUMED,
                                 start=ANCHOR, end=ANCHOR, adjustflag=flag)[ANCHOR]
        for basis, flag in (("raw", "3"), ("hfq", "1"))
    }
    require(resume_rows["raw"]["tradestatus"] == resume_rows["hfq"]["tradestatus"] == "0",
            "PERSONAL_ALTERNATE_RESUMED_STOCK_ANCHOR_STATUS")
    return anchors, retained, resume_rows


def _records(root, pins, anchors, benchmark, resume_rows, scope, pin, now, window):
    session = window.session
    daily, kclock = _money(root, pins, "daily_kline", session, now)
    old_factors, old_clock = _money(root, pins, "adj_factor", window.anchor, now)
    factors, new_clock = _money(root, pins, "adj_factor", session, now)
    quotes = json.loads(_file(root, "tencent/quote-candidate.json", pins["tencent/quote-candidate.json"]))
    qclock = _instant(quotes["observed_at"])
    require(quotes["session"] == session and _instant(session + "T16:30:00+08:00") <= qclock <= now
            and set(quotes["quotes"]) == {_compact(code) for code in scope},
            "PERSONAL_ALTERNATE_TENCENT_SCOPE")
    if not window.legacy:
        universe_name = "tencent-universe-manifest.json"
        universe_pin = pins[universe_name]
        universe = json.loads(_file(root, universe_name, universe_pin))["instruments"]
        require(quotes["schema_version"] == "qtrade.tencent-close-candidate.v1"
                and quotes["universe_manifest_sha256"] == universe_pin
                and len(universe) == len(scope) - 1
                and set(universe) == {_compact(code) for code in scope if code != ETF}
                and {code for code in scope if code != ETF and _day_code(code) in daily}
                == {code for code in scope if code != ETF
                    and quotes["quotes"][_compact(code)]["quote_state"] == "OBSERVED_TRADE"},
                "PERSONAL_ALTERNATE_TENCENT_TRADE_GRID")
    clock = max(kclock, qclock, old_clock, new_clock)
    counts = Counter()
    result = {}
    actual_changes = set()
    for code in scope:
        if code == ETF:
            continue
        observed, quote = None, quotes["quotes"][_compact(code)]
        name = _day_code(code)
        if name in old_factors and name in factors:
            old = _dec(old_factors[name]["adj_factor"])
            new = _dec(factors[name]["adj_factor"])
            if old != new:
                actual_changes.add(code)
        observations = {}
        reason = "DAILY_RAW_SOURCE_NOT_AVAILABLE"
        if name in daily:
            observed = _raw_bar(daily[name], money=True)
            st = None
            if quote.get("quote_state") == "OBSERVED_TRADE" and quote.get("tradestatus") == "1":
                qc = _instant(quote["observed_at"])
                at = _instant(quote["quote_at"])
                require(_instant(session + "T15:00:00+08:00") <= at <= qc <= qclock,
                        "PERSONAL_ALTERNATE_TENCENT_ROW_CLOCK")
                require(all(observed[field] == _prices(quote)[field] for field in PRICES),
                        "PERSONAL_ALTERNATE_TENCENT_RAW_PRICE_CONFLICT_" + _compact(code))
                require(abs(observed["volume"] - _dec(quote["volume_shares_rounded"])) <= 50
                        and abs(observed["amount"] - _dec(quote["amount_cny"])) <= Decimal("0.50")
                        and pins["tencent/" + quote["raw_file"]] == quote["raw_sha256"],
                        "PERSONAL_ALTERNATE_TENCENT_OBSERVATION_BINDING_" + _compact(code))
                counts["cross_source_matched_stocks"] += 1
                if quote.get("is_st") in {"0", "1"}:
                    st = quote["is_st"]
                    counts["current_st_status_verified"] += 1
            observations["raw"] = _observation(
                code, observed, st, clock, pin, basis="MONEY_TREE_DAILY_KLINE", window=window)
            counts["stock_raw"] += 1
            reason = "SAME_BASIS_HFQ_UNAVAILABLE"
            anchor = anchors.get(code, {})
            if window.legacy and code == RESUMED:
                require(st == "1" and observed["preclose"] == _dec(resume_rows["raw"]["close"]),
                        "PERSONAL_ALTERNATE_RESUMED_STOCK_REFERENCE")
                anchor = {"adjustment_valid": True, "close": resume_rows["raw"]["close"],
                          "hfq_close": resume_rows["hfq"]["close"]}
            if (anchor.get("adjustment_valid") and name in old_factors and name in factors
                    and code not in actual_changes and old > 0
                    and (window.legacy or observed["preclose"] == _dec(anchor["close"]))):
                factor = _dec(anchor["hfq_close"]) / _dec(anchor["close"])
                observations["hfq"] = _observation(
                    code, observed, st, clock, pin, factor=factor,
                    basis="MONEY_TREE_FACTOR_CONTINUITY_FROM_BAOSTOCK_HFQ", window=window)
                counts["stock_adjusted"] += 1
            elif code in actual_changes:
                reason = "CORPORATE_ACTION_HFQ_BASIS_UNCERTIFIED"
        result[code] = _entry(code, observations, clock, reason, session)

    require(actual_changes == window.factor_changes, "PERSONAL_ALTERNATE_FACTOR_TRANSITION_SCOPE")
    raw_etf, etf_clock = _etf(root, pins, benchmark, now, window)
    clocks = max(clock, etf_clock)
    result[ETF] = _entry(ETF, {
        "raw": _observation(ETF, raw_etf, None, clocks, pin, basis="TENCENT_YAHOO_ETF_RAW", window=window),
        "hfq": _observation(
            ETF, raw_etf, None, clocks, pin, basis="ETF_FACTOR_CONTINUITY_FROM_BAOSTOCK_HFQ",
            factor=_dec(benchmark["hfq"]["close"]) / _dec(benchmark["raw"]["close"]), window=window),
    }, clocks, None, session)
    return result, counts, clocks


def _etf(root, pins, benchmark, now, window):
    def read(name):
        relative = "etf/" + name
        return json.loads(_file(root, relative, pins[relative]))

    document = read("etf-candidate.json")
    evidence = document["evidence"]
    session, anchor = window.session, window.anchor
    require(document["schema_version"] == "qtrade.free-etf-close-candidate.v1"
            and document["session"] == session and document["symbol"] == "SH510300"
            and document["previous_session"] == anchor
            and document["historical_pit_certified"] is False
            and document["tradestatus"] == "1", "PERSONAL_ALTERNATE_ETF_SOURCE")
    clock = _instant(document["observed_at"])
    raw = _raw_bar(document)
    require(_instant(session + "T16:30:00+08:00") <= clock <= now
            and raw["preclose"] == _dec(benchmark["raw"]["close"])
            and evidence["previous_exact_volume"] == int(benchmark["raw"]["volume"])
            and pins[window.anchor_csv_name] == evidence["accepted_anchor_sha256"]
            and evidence["tencent_snapshot_sha256"] == pins["tencent/quote-candidate.json"],
            "PERSONAL_ALTERNATE_ETF_ANCHOR_BINDING")
    raw_yahoo = read("yahoo-daily.json")
    raw_tencent = read("tencent-raw-daily.json")
    for name, source in (("yahoo_daily_chart", "yahoo-daily.json"),
                         ("tencent_raw_chart", "tencent-raw-daily.json")):
        proof = evidence[name]
        require(proof["raw_file"] == source and proof["sha256"] == pins["etf/" + source]
                and proof["http_status"] == 200
                and _instant(proof["requested_at"]) <= _instant(proof["observed_at"]) <= clock,
                "PERSONAL_ALTERNATE_ETF_ORIGINAL_PIN")
    chart, = raw_yahoo["chart"]["result"]
    yahoo, = chart["indicators"]["quote"]
    yahoo_adjusted, = chart["indicators"]["adjclose"]
    yahoo_days = [datetime.fromtimestamp(stamp, _instant(session + "T15:00:00+08:00").tzinfo)
                  .date().isoformat() for stamp in chart["timestamp"]]
    require(chart["meta"]["symbol"] == "510300.SS" and yahoo_days == [anchor, session]
            and chart.get("events", {}) == {}
            and yahoo_adjusted["adjclose"] == yahoo["close"]
            and yahoo["volume"] == [int(benchmark["raw"]["volume"]), int(raw["volume"])]
            and chart["meta"]["regularMarketVolume"] == int(raw["volume"]),
            "PERSONAL_ALTERNATE_ETF_YAHOO_ACTION_OR_VOLUME_CONFLICT")
    tencent = raw_tencent["data"]["sh510300"]
    require([row[0] for row in tencent["day"]] == [anchor, session]
            and _dec(tencent["qt"]["sh510300"][35].split("/")[2]) == raw["amount"],
            "PERSONAL_ALTERNATE_ETF_TENCENT_CLOCK_OR_AMOUNT")
    for i, actual in enumerate((benchmark["raw"], raw)):
        for name, position in (("open",1), ("close",2), ("high",3), ("low",4)):
            require(_dec(yahoo[name][i]).quantize(Decimal("0.001")) == _dec(actual[name])
                    == _dec(tencent["day"][i][position]), "PERSONAL_ALTERNATE_ETF_RAW_CONFLICT")
    return raw, clock


def _entry(code, observations, observed, error, session):
    observed_both = {"raw", "hfq"} <= observations.keys()
    value = {"instrument": code, "session": session, "attempts": 1,
             "state": "OBSERVED" if observed_both else "UNKNOWN", "observations": observations,
             "observed_at": observed.isoformat()}
    if not observed_both:
        value["error_code"] = error
    return value


def _capture_records(daily_root, day, records):
    folder = daily_root / "collection" / day
    existing = list(folder.iterdir()) if folder.exists() else []
    expected = {name + ".json" for name in records}
    require(all(path.name in expected and path.is_file() and not path.is_symlink()
                and json.loads(path.read_bytes()) == records[path.stem] for path in existing),
            "PERSONAL_ALTERNATE_EXISTING_COLLECTION_CONFLICT")
    for code, record in records.items():
        publish_once(folder / (code + ".json"), record)


def prepare_close(config, daily_root, bootstrap, day, reference):
    """Verify the sealed input and reconstruct the exact native collector rows."""
    root, manifest, window = _input(reference)
    require(day == window.session and Path(config["runtime_root"]).resolve() == daily_root.resolve(),
            "PERSONAL_ALTERNATE_RUNTIME_SCOPE")
    if not window.legacy:
        calendar = account_config(Path(config["paper_root"]))["calendar"]
        index = calendar.index(day)
        require(index > 0 and calendar[index - 1] == window.anchor,
                "PERSONAL_ALTERNATE_CALENDAR_SEQUENCE")
    pins = manifest["files"]
    # Verify physical reference responses and issuer originals pinned to the receipt.
    for name, expected in pins.items():
        _file(root, name, expected)
    now = datetime.now(UTC)
    previous, previous_clock = _money(root, pins, "daily_kline", window.anchor, now)
    scope = [*bootstrap["instruments"], ETF]
    anchors, benchmark, resume_rows = _check_previous(daily_root, bootstrap, previous, window)
    records, counts, clock = _records(
        root, pins, anchors, benchmark, resume_rows, scope, reference["sha256"], now, window)
    clock = max(clock, previous_clock)
    for code in manifest["required_observed_instruments"]:
        require(records[code]["state"] == "OBSERVED",
                "PERSONAL_ALTERNATE_REQUIRED_PRICE_OR_BASIS_" + _compact(code))
    require(len(anchors) == window.previous_raw and counts["stock_raw"] == window.stock_raw
            and counts["stock_adjusted"] == window.stock_adjusted
            and counts["stock_raw"] == counts["cross_source_matched_stocks"]
            == counts["current_st_status_verified"],
            "PERSONAL_ALTERNATE_COMPLETE_OBSERVED_PRICE_COVERAGE")
    audit = {
        "schema_version": "qtrade.personal-external-close-observed.v1", "session": day,
        "input_manifest": reference, "anchor_manifest_sha256": window.anchor_manifest_pin,
        "published_anchor_manifest_sha256": ANCHOR_STATE_PIN if window.legacy else window.anchor_manifest_pin,
        "source_observed_at": clock.isoformat(),
        "coverage": {**counts, "previous_cross_source_matches": len(anchors),
                     "expected_instruments": len(scope)},
        "corporate_action_hfq_unknown": sorted(window.factor_changes),
        "historical_pit_certified": False, "live_trading_enabled": False,
        "broker_orders_enabled": False,
    }
    if window.legacy:
        audit["resumed_stock_prior_capture_sha256"] = RESUMED_PIN
    return {"records": records, "total": len(scope), "attempted": len(records),
            "observed": sum(row["state"] == "OBSERVED" for row in records.values()),
            "alternate_source_audit": audit}


def collect_close(config, daily_root, bootstrap, day, reference):
    progress = prepare_close(config, daily_root, bootstrap, day, reference)
    _capture_records(daily_root, day, progress["records"])
    return progress


def _verify_bundle(bundle, root, reference, day):
    folder = Path(bundle["root"]).resolve()
    require(folder.parent == root / "snapshots" / day, "PERSONAL_ALTERNATE_BUNDLE_PATH")
    manifest = json.loads(_file(folder, "manifest.json", bundle["manifest_pin"]))
    require(manifest["sessions"][-1] == day
            and manifest["alternate_source"]["input_manifest"] == reference
            and manifest["expected_symbols"] == 2760
            and manifest["actual_observed_symbols"] > 0
            and manifest["live_trading_enabled"] is False,
            "PERSONAL_ALTERNATE_BUNDLE_BINDING")
    require(_instant(manifest["alternate_source"]["source_observed_at"])
            <= _instant(bundle["observed_at"]) == _instant(manifest["observed_at"])
            <= datetime.now(UTC),
            "PERSONAL_ALTERNATE_BUNDLE_CLOCK")
    for name, metadata in manifest["files"].items():
        shard = _file(folder, name, metadata["sha256"])
        require(len(shard) == metadata["bytes"], "PERSONAL_ALTERNATE_BUNDLE_SOURCE_SIZE")
    _file(folder, "benchmark-observation.json", manifest["benchmark_observation_sha256"])
    return bundle


def _materialize(config, root, bootstrap, state, day, progress, *, daily, reference):
    accepted = []
    for path in (root / "snapshots" / day).glob("*/bundle.json"):
        bundle = daily._read(path)
        manifest = daily._read(path.parent / "manifest.json")
        require(manifest.get("alternate_source", {}).get("input_manifest") == reference,
                "PERSONAL_ALTERNATE_EXISTING_BUNDLE_CONFLICT")
        accepted.append(_verify_bundle(bundle, root, reference, day))
    require(len(accepted) <= 1, "PERSONAL_ALTERNATE_DUPLICATE_RELEASE")
    if accepted:
        return accepted[0]
    bundle = daily.materialize_day(config, root, bootstrap, state, day, progress)
    return _verify_bundle(bundle, root, reference, day)


def run_source_tick(config, ordinary_tick, daily, reference):
    """Switch only the pinned market session and preserve the C0 account."""
    from fcntl import LOCK_EX, LOCK_NB, flock

    _, _, window = _input(reference)
    root = Path(config["runtime_root"]).resolve()
    with (root / ".shared-close-owner.lock").open("a") as lock:
        flock(lock.fileno(), LOCK_EX | LOCK_NB)
        market = daily._read(root / "state.json")
        if market["last_session"] >= window.session:
            return ordinary_tick(config)
        require(market["last_session"] == window.anchor, "PERSONAL_ALTERNATE_CONTINUOUS_PREFIX")
        if market.get("pending_bundle"):
            _verify_bundle(daily._read(market["pending_bundle"]), root, reference, window.session)
        result = daily.tick(
            config, collector=partial(collect_close, reference=reference),
            materializer=partial(_materialize, daily=daily, reference=reference),
            source_only=True,
        )
        if result.get("session") == window.session and result.get("state") in {
            "ACCOUNT_RECONCILIATION_REQUIRED", "SESSION_COMPLETE",
        }:
            result["last_source_session"] = window.session
            result["source_readiness"] = {
                "state": "ALTERNATE_PAPER_CLOSE_ACCEPTED",
                "target_day": window.session, "input_manifest": reference,
            }
            daily._write(root / "status.json", result)
        return result
