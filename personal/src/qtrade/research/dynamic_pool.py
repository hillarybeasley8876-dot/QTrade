"""Independent retrospective A-share data, with day-local eligibility and no fills.

This contract never grants production/Paper admission.  Historical observations
retain their actual collection clock; vendor backfills are not certified PIT.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter, deque
from collections.abc import Callable
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, cast

SCHEMA = "qtrade.dynamic-pool.v1"
SEED = "qtrade-dynamic-a4000-v1"
FIELDS = "date,code,open,high,low,close,preclose,volume,amount,adjustflag,tradestatus,isST"
ALTERNATE_DAILY_OBSERVATION = "qtrade.personal-alternate-daily-observation.v1"
_ALTERNATE_BASIS = {
    "3": {"MONEY_TREE_DAILY_KLINE", "TENCENT_YAHOO_ETF_RAW"},
    "1": {"MONEY_TREE_FACTOR_CONTINUITY_FROM_BAOSTOCK_HFQ", "ETF_FACTOR_CONTINUITY_FROM_BAOSTOCK_HFQ"},
}
SEGMENTS = [
    {"name": "train", "start": "2024-01-02", "end": "2024-12-31"},
    {"name": "valid", "start": "2025-01-02", "end": "2025-12-31"},
    {
        "name": "test",
        "start": "2026-01-05",
        "end": "2026-10-29",
        "classification": "PREVIOUSLY_OBSERVED_HISTORY",
    },
]
PRICE_FIELDS = ("open", "high", "low", "close")


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: Any, *, immutable: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        + "\n"
    ).encode()
    if immutable:
        with path.open("xb") as stream:
            stream.write(data)
    else:
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)


def read_json(path: Path) -> Any:
    if path.is_symlink():
        raise ValueError("DYNAMIC_POOL_SYMLINK_FORBIDDEN")
    return json.loads(path.read_bytes())


def _clock(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed > datetime.now(UTC):
        raise ValueError("DYNAMIC_POOL_SOURCE_CLOCK_INVALID")
    return parsed


def select_universe(
    master: list[dict[str, str]], *, start: str, end: str, count: int = 4000, seed: str = SEED
) -> tuple[list[str], dict[str, int]]:
    """Lifecycle intersection is fixed before fetching any price completeness."""
    date.fromisoformat(start)
    date.fromisoformat(end)
    if start > end or count < 1:
        raise ValueError("DYNAMIC_POOL_SCOPE_INVALID")
    codes = [r["code"] for r in master]
    if len(codes) != len(set(codes)):
        raise ValueError("DYNAMIC_POOL_DUPLICATE_MASTER_CODE")
    shares = [
        r
        for r in master
        if r.get("type") == "1" and r["code"].startswith(("sh.60", "sh.68", "sz.00", "sz.30"))
    ]
    for row in shares:
        if row.get("ipoDate"):
            date.fromisoformat(row["ipoDate"])
        if row.get("outDate"):
            date.fromisoformat(row["outDate"])
    eligible = [
        r
        for r in shares
        if r.get("ipoDate")
        and r["ipoDate"] <= end
        and (not r.get("outDate") or r["outDate"] >= start)
    ]
    ordered = sorted(
        (r["code"] for r in eligible),
        key=lambda code: (hashlib.sha256((seed + "|" + code).encode()).hexdigest(), code),
    )
    if len(ordered) < count:
        raise ValueError("DYNAMIC_POOL_CANDIDATE_COUNT_INSUFFICIENT")
    return ordered[:count], {
        "all_master_rows": len(master),
        "all_a_share_candidates": len(shares),
        "lifecycle_intersection_candidates": len(eligible),
        "lifecycle_intersection_delisted": sum(bool(r.get("outDate")) for r in eligible),
        "selected_instruments": count,
        "selected_delisted": sum(
            bool(r.get("outDate")) for r in eligible if r["code"] in set(ordered[:count])
        ),
    }


def build_contract(
    *,
    master_sha256: str,
    calendar_sha256: str,
    instruments: list[str],
    sessions: list[str],
    start: str,
    end: str,
    feature_lookback_sessions: int = 60,
) -> dict[str, Any]:
    if (
        not sessions
        or sessions != sorted(set(sessions))
        or sessions[0] < start
        or sessions[-1] > end
        or feature_lookback_sessions < 1
    ):
        raise ValueError("DYNAMIC_POOL_CALENDAR_INVALID")
    body = {
        "schema_version": SCHEMA,
        "start": start,
        "end": end,
        "target_instruments": len(instruments),
        "instruments": instruments,
        "sessions": sessions,
        "master_sha256": master_sha256,
        "calendar_sha256": calendar_sha256,
        "selection": {
            "security_type": "1",
            "markets": ["sh", "sz"],
            "prefixes": ["sh.60", "sh.68", "sz.00", "sz.30"],
            "order": "SHA256(seed+'|'+code)",
            "seed": SEED,
            "include_delisted": True,
            "lifecycle_intersects_window": True,
            "no_history_completeness_filter": True,
        },
        "feature_lookback_sessions": feature_lookback_sessions,
        "feature_window_price_points": feature_lookback_sessions + 1,
        "label": {
            "formula": "close[t+1]/close[t]-1",
            "horizon_sessions": 1,
            "basis": "VENDOR_HFQ_ADJUSTFLAG_1_FLOAT64",
            "purge": "ENDPOINT_WITHIN_SEGMENT",
        },
        "segments": [dict(s, end=min(s["end"], end)) for s in SEGMENTS],
        "knowledge_mode": "RETROSPECTIVE_RECONSTRUCTION",
        "historical_pit_certified": False,
        "historical_available_at": None,
        "benchmark": {
            "code": "sh.510300",
            "separate_from_stock_count": True,
            "isST_applicable": False,
        },
        "price_basis": {"raw": "3", "hfq": "1", "future_qfq_anchor_used": False},
        "execution_admitted": False,
        "live_trading_enabled": False,
        "limitations": [
            "VENDOR_BACKFILL_NOT_CERTIFIED_PIT",
            "VENDOR_HFQ_NOT_INDEPENDENT_CORPORATE_ACTION_CERTIFICATION",
            "CURRENT_MASTER_IS_NOT_HISTORICAL_UNIVERSE_PUBLICATION",
            "STANDARD_LIMIT_RULES_DERIVED_SPECIAL_EVENTS_UNCERTIFIED",
            "EXECUTION_DAY_STATUS_VOLUME_ARE_RETROSPECTIVE_DAILY_PROXIES",
            "FULL_DAY_OUTSIDE_BAND_IS_POSTHOC_QUALITY_QUARANTINE",
            "DAILY_LIMIT_CONTACT_CANNOT_PROVE_INTRADAY_QUEUE_FILL",
            "NO_PAPER_OR_LIVE_AUTHORITY",
        ],
    }
    return {**body, "dataset_id": digest(body)}


def _number(value: Any) -> float | None:
    try:
        v = float(value)
    except (ValueError, TypeError):
        return None
    return v if math.isfinite(v) else None


def valid_bar(row: dict[str, Any] | None, *, traded: bool = True) -> bool:
    if row is None:
        return False
    values = {k: _number(row.get(k)) for k in (*PRICE_FIELDS, "volume", "amount")}
    if any(v is None for v in values.values()):
        return False
    opening, high, low, close, volume, amount = (
        cast(float, values[k]) for k in (*PRICE_FIELDS, "volume", "amount")
    )
    return bool(
        min(opening, high, low, close) > 0
        and low <= min(opening, close)
        and high >= max(opening, close)
        and high >= low
        and (volume > 0 and amount > 0 if traded else volume >= 0 and amount >= 0)
    )


def _source_rows(
    record: dict[str, Any] | None, *, code: str, start: str, end: str, adjustflag: str
) -> dict[str, dict[str, str]]:
    if record is None:
        return {}
    expected = {
        "code": code,
        "fields": FIELDS,
        "start_date": start,
        "end_date": end,
        "frequency": "d",
        "adjustflag": adjustflag,
    }
    if (
        record.get("request") != expected
        or record.get("historical_available_at") is not None
        or record.get("historical_pit_certified") is not False
        or record.get("body_complete") is not True
    ):
        raise ValueError("DYNAMIC_POOL_SOURCE_BINDING_INVALID")
    alternate = record.get("schema_version") == ALTERNATE_DAILY_OBSERVATION
    observed_at = _clock(record["observed_at"])
    if alternate:
        if (
            start != end
            or record.get("source_basis") not in _ALTERNATE_BASIS[adjustflag]
            or observed_at < _clock(start + "T16:30:00+08:00")
            or not all(
                isinstance(record.get(field), str)
                and len(record[field]) == 64
                and all(char in "0123456789abcdef" for char in record[field])
                for field in ("input_manifest_sha256", "anchor_manifest_sha256")
            )
            or any(field in record for field in ("sdk_error_code", "sdk_page_size", "sdk_terminal_page_rows"))
        ):
            raise ValueError("DYNAMIC_POOL_ALTERNATE_SOURCE_BINDING_INVALID")
    else:
        if record.get("sdk_error_code") != "0":
            raise ValueError("DYNAMIC_POOL_SOURCE_BINDING_INVALID")
        if record.get("transport_diagnostics") or (
            "sdk_terminal_page_rows" in record
            and record["sdk_terminal_page_rows"] == record.get("sdk_page_size")
        ):
            raise ValueError("DYNAMIC_POOL_SOURCE_TRANSPORT_INCOMPLETE")
        if _clock(record["query_started_at"]) > observed_at:
            raise ValueError("DYNAMIC_POOL_SOURCE_CLOCK_ORDER_INVALID")
    rows = record["rows"]
    if alternate and (
        len(rows) != 1 or rows[0].get("adjustflag") != adjustflag
        or rows[0].get("tradestatus") != "1" or rows[0].get("isST") not in {"0", "1", None}
        or not valid_bar(rows[0]) or (_number(rows[0].get("preclose")) or 0) <= 0
    ):
        raise ValueError("DYNAMIC_POOL_ALTERNATE_SOURCE_ROW_INVALID")
    if [r["date"] for r in rows] != sorted({r["date"] for r in rows}):
        raise ValueError("DYNAMIC_POOL_DUPLICATE_OR_UNSORTED_SOURCE")
    for row in rows:
        date.fromisoformat(row["date"])
        if (
            row.get("code") != code
            or row.get("adjustflag") not in ({"1", "3"} if adjustflag == "1" else {"3"})
            or not start <= row["date"] <= end
            or set(row) != set(FIELDS.split(","))
        ):
            raise ValueError("DYNAMIC_POOL_SOURCE_ROW_IDENTITY_INVALID")
    return {r["date"]: r for r in rows}


def verify_fragments(root: Path, record: dict[str, Any]) -> int:
    """Rebuild the aggregate from pinned successful annual responses."""
    request = record["request"]
    if record.get("assembly") != "CONCATENATE_ALL_REQUESTED_ANNUAL_FRAGMENTS_NO_PRICE_FILL":
        raise ValueError("DYNAMIC_POOL_FRAGMENT_ASSEMBLY_REQUIRED")
    fragments = record.get("fragments", [])
    years = range(int(request["start_date"][:4]), int(request["end_date"][:4]) + 1)
    if len(fragments) != len(years):
        raise ValueError("DYNAMIC_POOL_FRAGMENT_COUNT_INVALID")
    rebuilt = []
    clocks = []
    for year, ref in zip(years, fragments, strict=True):
        path = root / ref["path"]
        start = max(request["start_date"], f"{year}-01-01")
        end = min(request["end_date"], f"{year}-12-31")
        if (
            not path.resolve().is_relative_to(root.resolve())
            or not path.is_file()
            or file_hash(path) != ref["sha256"]
            or path.stat().st_size != ref["bytes"]
            or ref["start"] != start
            or ref["end"] != end
            or ref["body_complete"] is not True
        ):
            raise ValueError("DYNAMIC_POOL_FRAGMENT_PIN_INVALID")
        part = read_json(path)
        _source_rows(
            part, code=request["code"], start=start, end=end, adjustflag=request["adjustflag"]
        )
        if (
            part.get("transport_diagnostics") != ""
            or not 0 <= part.get("sdk_terminal_page_rows", -1) < part.get("sdk_page_size", 0)
            or part["observed_at"] != ref["observed_at"]
        ):
            raise ValueError("DYNAMIC_POOL_FRAGMENT_TERMINAL_PAGE_INVALID")
        rebuilt.extend(part["rows"])
        clocks.append(part["observed_at"])
    if rebuilt != record["rows"] or max(clocks) != record["observed_at"]:
        raise ValueError("DYNAMIC_POOL_FRAGMENT_REASSEMBLY_MISMATCH")
    return len(rebuilt)


def price_limits(
    code: str,
    day: str,
    *,
    preclose: Any,
    is_st: str | None,
    ipo_date: str,
    listing_session_age: int,
) -> tuple[float | None, float | None, str]:
    """Standard price limits only. Unknown early listing/special events stay blocked.

    2026 main-board ST changes take effect July 6.  These are derived research
    limits, never historical official per-security limit-price certification.
    """
    previous = _number(preclose)
    if previous is None or previous <= 0 or is_st not in {"0", "1"}:
        return None, None, "UNKNOWN_PRECLOSE_OR_ST"
    if listing_session_age < 5:
        return None, None, "IPO_FIRST_FIVE_SESSIONS_UNMODELED"
    if code.startswith("sh.68"):
        fraction, rule = "0.20", "STAR_20"
    elif code.startswith("sz.30") and day >= "2020-08-24":
        fraction, rule = "0.20", "CHINEXT_20_FROM_20200824"
    elif is_st == "1":
        fraction = "0.10" if day >= "2026-07-06" else "0.05"
        rule = "MAIN_ST_10_FROM_20260706" if fraction == "0.10" else "MAIN_ST_5"
    else:
        fraction, rule = "0.10", "ORDINARY_10"
    previous_decimal, rate = Decimal(str(preclose)), Decimal(fraction)
    up = (previous_decimal * (1 + rate)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    down = (previous_decimal * (1 - rate)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return float(up), float(down), rule + "_DERIVED_SPECIAL_EVENTS_UNCERTIFIED"


def build_daily(
    contract: dict[str, Any],
    security: dict[str, str],
    raw_record: dict[str, Any] | None,
    adjusted_record: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """One explicit row per calendar session. No bfill/ffill or survivor filtering."""
    code, sessions = security["code"], contract["sessions"]
    raw = _source_rows(
        raw_record, code=code, start=contract["start"], end=contract["end"], adjustflag="3"
    )
    adjusted = _source_rows(
        adjusted_record, code=code, start=contract["start"], end=contract["end"], adjustflag="1"
    )
    if (set(raw) | set(adjusted)) - set(sessions):
        raise ValueError("DYNAMIC_POOL_SOURCE_OUTSIDE_TRADING_CALENDAR")
    result: list[dict[str, Any]] = []
    history: deque[bool] = deque(maxlen=contract["feature_lookback_sessions"] + 1)
    ipo, out = security.get("ipoDate", ""), security.get("outDate", "")
    age = sum(1 for day in sessions if ipo and ipo <= day < sessions[0])
    # Listings older than the requested history have already passed IPO sessions.
    if (
        ipo
        and ipo < sessions[0]
        and (date.fromisoformat(sessions[0]) - date.fromisoformat(ipo)).days >= 30
    ):
        age = 5
    train = next(s for s in contract["segments"] if s["name"] == "train")
    for day in sessions:
        candidate = bool(ipo and ipo <= day and (not out or day < out))
        state = (
            "UNKNOWN"
            if not ipo
            else "PRE_IPO"
            if day < ipo
            else "DELISTED"
            if out and day >= out
            else "LISTED"
        )
        source, hfq = raw.get(day, {}), adjusted.get(day, {})
        status, st = (source.get("tradestatus"), source.get("isST")) if source else (None, None)
        raw_ok = candidate and status == "1" and valid_bar(source)
        # Some HFQ requests return an IPO-day row labelled raw=3. Preserve the
        # actual flag and mark adjustment unknown, without assuming factor=1.
        adjusted_ok = bool(raw_ok and hfq.get("adjustflag") == "1" and valid_bar(hfq))
        factor: float | None = float(hfq["close"]) / float(source["close"]) if adjusted_ok else None
        # A single positive factor must explain every adjusted OHLC field, allowing
        # the vendor's four-decimal rounding. Reject inconsistent adjustment pairs.
        if adjusted_ok and any(
            abs(float(hfq[k]) - float(source[k]) * cast(float, factor))
            > max(0.001, abs(float(hfq[k])) * 0.0002)
            for k in PRICE_FIELDS
        ):
            adjusted_ok, factor = False, None
        history.append(bool(adjusted_ok))
        feature = len(history) == history.maxlen and all(history)
        score = bool(candidate and feature and status == "1" and st == "0")
        reasons = []
        if not candidate:
            reasons.append(state)
        if not source:
            reasons.append("RAW_OBSERVATION_MISSING")
        elif status == "0":
            reasons.append("SUSPENDED")
        elif status != "1":
            reasons.append("TRADE_STATUS_UNKNOWN")
        if candidate and not raw_ok and status != "0":
            reasons.append("RAW_OHLCV_INVALID_OR_NONTRADED")
        if not adjusted_ok:
            reasons.append("ADJUSTMENT_MISSING_OR_INVALID")
        if hfq and hfq.get("adjustflag") != "1":
            reasons.append("HFQ_RETURNED_RAW_FLAG_UNCERTIFIED")
        if st not in {"0", "1"}:
            reasons.append("ST_STATUS_UNKNOWN")
        elif st == "1":
            reasons.append("ST_EXCLUDED")
        if not feature:
            reasons.append("FEATURE_HISTORY_INCOMPLETE")
        up, down, rule = price_limits(
            code,
            day,
            preclose=source.get("preclose") if source else None,
            is_st=st,
            ipo_date=ipo,
            listing_session_age=age,
        )
        if candidate:
            age += 1
        if up is None:
            reasons.append(rule)
        # An observed price outside its standard band reveals a special event or
        # inconsistent reference. It must not be coerced into an ordinary band.
        if (
            raw_ok
            and up is not None
            and (
                float(source["high"]) > up + 0.011
                or float(source["low"]) < cast(float, down) - 0.011
            )
        ):
            up, down, rule = None, None, "SPECIAL_EVENT_OR_LIMIT_REFERENCE_UNKNOWN"
            reasons.append(rule)
        buy = bool(score and up is not None and float(source["open"]) < up - 0.005)
        sell = bool(
            candidate
            and raw_ok
            and st in {"0", "1"}
            and down is not None
            and float(source["open"]) > down + 0.005
        )
        if score and up is not None and not buy:
            reasons.append("OPEN_AT_LIMIT_UP_BUY_BLOCK")
        if raw_ok and down is not None and not sell:
            reasons.append("OPEN_AT_LIMIT_DOWN_SELL_BLOCK")
        item = {
            "date": day,
            "instrument": code,
            "candidate": candidate,
            "list_state": state,
            "tradestatus": status,
            "is_st": st,
            "raw_valid": bool(raw_ok),
            "adjustment_valid": bool(adjusted_ok),
            "feature_valid": feature,
            "score_eligible": score,
            "valuation_eligible": bool(raw_ok),
            "buy_eligible": buy,
            "sell_eligible": sell,
            "exclusion_reasons": reasons,
            "factor": factor,
            "limit_up": up,
            "limit_down": down,
            "limit_rule": rule,
            "t_plus_one": True,
            "sell_requires_previous_session_position": True,
            "execution_admitted": False,
            "source_observed_at": cast(dict[str, Any], raw_record)["observed_at"]
            if source
            else None,
            "historical_available_at": None,
            "historical_pit_certified": False,
        }
        for field in (*PRICE_FIELDS, "preclose", "volume", "amount"):
            item[field] = _number(source.get(field)) if source and raw_ok else None
        for field in PRICE_FIELDS:
            item["hfq_" + field] = _number(hfq.get(field)) if hfq and adjusted_ok else None
        result.append(item)
    for index, item in enumerate(result):
        following = result[index + 1] if index + 1 < len(result) else {}
        label_ok = bool(
            item["adjustment_valid"]
            and following
            and following["candidate"]
            and following["adjustment_valid"]
        )
        item["label_endpoint"] = following["date"] if following else None
        item["label_eligible"] = label_ok
        item["label"] = (following["hfq_close"] / item["hfq_close"] - 1) if label_ok else None
        item["train_eligible"] = bool(
            item["score_eligible"]
            and label_ok
            and train["start"] <= item["date"] <= train["end"]
            and item["label_endpoint"] <= train["end"]
        )
        item["train_exclusion_reasons"] = (
            ([] if label_ok else ["LABEL_ENDPOINT_PRICE_UNAVAILABLE"])
            + ([] if train["start"] <= item["date"] <= train["end"] else ["OUTSIDE_TRAIN_SEGMENT"])
            + (
                ["LABEL_ENDPOINT_OUTSIDE_TRAIN_SEGMENT"]
                if label_ok and item["date"] <= train["end"] < item["label_endpoint"]
                else []
            )
        )
    return result


def parquet_schema() -> Any:
    import pyarrow as pa  # type: ignore[import-untyped]

    strings = [
        "date",
        "instrument",
        "list_state",
        "tradestatus",
        "is_st",
        "limit_rule",
        "source_observed_at",
        "historical_available_at",
        "label_endpoint",
    ]
    booleans = [
        "candidate",
        "raw_valid",
        "adjustment_valid",
        "feature_valid",
        "score_eligible",
        "valuation_eligible",
        "buy_eligible",
        "sell_eligible",
        "t_plus_one",
        "sell_requires_previous_session_position",
        "execution_admitted",
        "historical_pit_certified",
        "label_eligible",
        "train_eligible",
    ]
    numbers = [
        *PRICE_FIELDS,
        "preclose",
        "volume",
        "amount",
        "factor",
        "limit_up",
        "limit_down",
        *("hfq_" + p for p in PRICE_FIELDS),
        "label",
    ]
    return pa.schema(
        [(name, pa.string()) for name in strings]
        + [(name, pa.bool_()) for name in booleans]
        + [(name, pa.float64()) for name in numbers]
        + [
            (name, pa.list_(pa.string()))
            for name in ["exclusion_reasons", "train_exclusion_reasons"]
        ]
    )


def materialize_symbol(root: Path, code: str) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    contract = read_json(root / "contract.json")
    master = {r["code"]: r for r in read_json(root / "master.json")["rows"]}
    records = [
        read_json(path) if path.exists() else None
        for path in [root / "raw" / code / "raw.json", root / "raw" / code / "hfq.json"]
    ]
    rows = build_daily(contract, master[code], *records)
    path = root / "daily" / (code + ".parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=parquet_schema())
    if path.exists():
        if pq.read_table(path).equals(table):
            return {"code": code, "rows": len(rows), "unchanged": True}
        raise ValueError("DYNAMIC_POOL_MATERIALIZED_FILE_IMMUTABLE")
    pq.write_table(table, path, compression="zstd")
    return {
        "code": code,
        "rows": len(rows),
        "counts": {
            flag: sum(bool(r[flag]) for r in rows)
            for flag in [
                "candidate",
                "raw_valid",
                "adjustment_valid",
                "feature_valid",
                "score_eligible",
                "label_eligible",
                "train_eligible",
                "buy_eligible",
                "sell_eligible",
            ]
        },
    }


def materialize_benchmark(root: Path) -> dict[str, Any]:
    """Domestic equity ETF quotes, separate from the 4000-stock universe.

    BaoStock's ETF isST value is not applicable and never becomes an ST filter.
    A usable ETF price series is not a dividend-reinvestment total-return index.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    contract = read_json(root / "contract.json")
    code = contract["benchmark"]["code"]
    raw_record = read_json(root / "raw" / code / "raw.json")
    hfq_record = read_json(root / "raw" / code / "hfq.json")
    raw = _source_rows(
        raw_record, code=code, start=contract["start"], end=contract["end"], adjustflag="3"
    )
    hfq = _source_rows(
        hfq_record, code=code, start=contract["start"], end=contract["end"], adjustflag="1"
    )
    records = []
    for day in contract["sessions"]:
        source, adjusted = raw.get(day, {}), hfq.get(day, {})
        valid = bool(source and source.get("tradestatus") == "1" and valid_bar(source))
        adjustment_valid = bool(valid and adjusted.get("adjustflag") == "1" and valid_bar(adjusted))
        previous = _number(source.get("preclose")) if source else None
        up, down = None, None
        if previous and previous > 0:
            up = float(
                (Decimal(str(previous)) * Decimal("1.10")).quantize(
                    Decimal("0.001"), rounding=ROUND_HALF_UP
                )
            )
            down = float(
                (Decimal(str(previous)) * Decimal("0.90")).quantize(
                    Decimal("0.001"), rounding=ROUND_HALF_UP
                )
            )
        row = {
            "date": day,
            "instrument": code,
            "raw_valid": valid,
            "adjustment_valid": adjustment_valid,
            "isST_applicable": False,
            "vendor_isST_not_applicable": source.get("isST") if source else None,
            "tradestatus": source.get("tradestatus") if source else None,
            "factor": float(adjusted["close"]) / float(source["close"])
            if adjustment_valid
            else None,
            "limit_up": up,
            "limit_down": down,
            "t_plus_one": True,
            "buy_eligible": bool(valid and up and float(source["open"]) < up - 0.0005),
            "sell_eligible": bool(valid and down and float(source["open"]) > down + 0.0005),
            "execution_admitted": False,
            "historical_pit_certified": False,
            "source_observed_at": raw_record["observed_at"] if source else None,
        }
        for field in (*PRICE_FIELDS, "preclose", "volume", "amount"):
            row[field] = _number(source.get(field)) if valid else None
        for field in PRICE_FIELDS:
            row["hfq_" + field] = _number(adjusted.get(field)) if adjustment_valid else None
        records.append(row)
    path = root / "benchmark" / "sh.510300.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(records)
    if path.exists():
        if not pq.read_table(path).equals(table):
            raise ValueError("DYNAMIC_POOL_BENCHMARK_IMMUTABLE")
    else:
        pq.write_table(table, path, compression="zstd")
    return {
        "instrument": code,
        "rows": len(records),
        "actual_raw_rows": sum(r["raw_valid"] for r in records),
        "actual_adjusted_rows": sum(r["adjustment_valid"] for r in records),
    }


def seal_manifest(root: Path, *,
                  manifest_writer: Callable[[Path, Any], None] | None = None) -> dict[str, Any]:
    """A frozen manifest may report INCOMPLETE; planned coverage is never actual."""
    contract = read_json(root / "contract.json")
    counters: Counter[str] = Counter()
    for code in contract["instruments"]:
        for basis, flag in [
            ("raw", "actual_raw_instruments"),
            ("hfq", "actual_adjusted_instruments"),
        ]:
            path = root / "raw" / code / (basis + ".json")
            if path.exists():
                record = read_json(path)
                rows = _source_rows(
                    record,
                    code=code,
                    start=contract["start"],
                    end=contract["end"],
                    adjustflag="3" if basis == "raw" else "1",
                )
                if any(
                    valid_bar(row)
                    and row.get("tradestatus") == "1"
                    and row.get("adjustflag") == ("3" if basis == "raw" else "1")
                    for row in rows.values()
                ):
                    counters[flag] += 1
                counters[basis + "_observed_rows"] += len(rows)
        counters["materialized_instruments"] += (root / "daily" / (code + ".parquet")).is_file()
    files = {}
    for path in sorted(root.rglob("*")):
        if (
            path.is_file()
            and path.name not in {"manifest.json", "progress.json", "quality-acceptance.json"}
            and not path.name.endswith(".tmp")
            and path.suffix in {".json", ".parquet"}
        ):
            if path.is_symlink():
                raise ValueError("DYNAMIC_POOL_SYMLINK_FORBIDDEN")
            files[path.relative_to(root).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": file_hash(path),
            }
    count = len(contract["instruments"])
    complete = all(
        counters[k] == count
        for k in [
            "actual_raw_instruments",
            "actual_adjusted_instruments",
            "materialized_instruments",
        ]
    )
    manifest = {
        "schema_version": "qtrade.dynamic-pool-manifest.v1",
        "dataset_id": contract["dataset_id"],
        "contract_sha256": file_hash(root / "contract.json"),
        "files": files,
        "coverage": {**dict(counters), "expected_instruments": count},
        "state": "PHYSICAL_COMPLETE_PENDING_INDEPENDENT_ACCEPTANCE" if complete else "INCOMPLETE",
        "formal_experiments_allowed": False,
        "historical_pit_certified": False,
        "sealed_at": datetime.now(UTC).isoformat(),
    }
    (write_json if manifest_writer is None else manifest_writer)(root / "manifest.json", manifest)
    return manifest


def load_general_dataset(
    root: Path, expected_sha256: str | None = None, *, verify_files: bool = True
) -> dict[str, Any]:
    root = Path(root).resolve()
    contract = read_json(root / "contract.json")
    if (
        contract.get("schema_version") != SCHEMA
        or digest({k: v for k, v in contract.items() if k != "dataset_id"})
        != contract["dataset_id"]
    ):
        raise ValueError("DYNAMIC_POOL_CONTRACT_IDENTITY_INVALID")
    path = root / "manifest.json"
    identity = file_hash(path) if path.exists() else None
    if expected_sha256 is not None and identity != expected_sha256:
        raise ValueError("DYNAMIC_POOL_MANIFEST_PIN_MISMATCH")
    manifest: dict[str, Any] = (
        read_json(path) if path.exists() else {"state": "COLLECTING", "coverage": {}}
    )
    if path.exists():
        if (
            manifest.get("schema_version") != "qtrade.dynamic-pool-manifest.v1"
            or manifest.get("dataset_id") != contract["dataset_id"]
            or not isinstance(manifest.get("files"), dict)
        ):
            raise ValueError("DYNAMIC_POOL_MANIFEST_STRUCTURE_INVALID")
        if manifest.get("contract_sha256") != file_hash(root / "contract.json"):
            raise ValueError("DYNAMIC_POOL_MANIFEST_CONTRACT_MISMATCH")
        if verify_files:
            for name, entry in manifest["files"].items():
                target = root / name
                if (
                    not target.resolve().is_relative_to(root)
                    or not target.is_file()
                    or target.stat().st_size != entry["bytes"]
                    or file_hash(target) != entry["sha256"]
                ):
                    raise ValueError("DYNAMIC_POOL_PHYSICAL_FILE_MISMATCH")
    quality = {
        **manifest["coverage"],
        "state": manifest["state"],
        "large_run_allowed": False,
        "reasons": ["INDEPENDENT_ACCEPTANCE_REQUIRED"],
    }
    if (root / "quality-acceptance.json").exists():
        from qtrade.research.research_dataset_acceptance import verify_acceptance

        accepted = verify_acceptance(
            root, expected_contract_sha256=file_hash(root / "contract.json")
        )
        quality.update(
            {"state": accepted["state"], "acceptance_sha256": accepted["acceptance_sha256"]}
        )
        if accepted["state"] == "PASSED" and accepted.get("formal_experiments_allowed") is True:
            quality.update({"large_run_allowed": True, "reasons": []})
        else:
            quality["reasons"] = ["WIRING_ONLY_OR_UNPASSED_INDEPENDENT_ACCEPTANCE"]
    return {
        "dataset_id": contract["dataset_id"],
        "version": contract["dataset_id"],
        "contract": contract,
        "contract_sha256": file_hash(root / "contract.json"),
        "manifest_sha256": identity,
        "instruments": contract["instruments"],
        "sessions": contract["sessions"],
        "quality": quality,
        "private_root": str(root),
        "physical_files_verified_in_this_read": bool(path.exists() and verify_files),
        "verification_mode": "FULL_FILE_BYTES" if verify_files else "MANIFEST_PINS_ONLY",
    }


def load_daily(root: Path, codes: list[str] | None = None) -> Any:
    import pandas as pd  # type: ignore[import-untyped]

    contract = read_json(Path(root) / "contract.json")
    selected = contract["instruments"] if codes is None else codes
    if set(selected) - set(contract["instruments"]):
        raise ValueError("DYNAMIC_POOL_CODE_OUTSIDE_UNIVERSE")
    return pd.concat(
        [pd.read_parquet(Path(root) / "daily" / (code + ".parquet")) for code in selected],
        ignore_index=True,
    )


def load_benchmark(root: Path) -> Any:
    import pandas as pd

    return pd.read_parquet(Path(root) / "benchmark" / "sh.510300.parquet")
