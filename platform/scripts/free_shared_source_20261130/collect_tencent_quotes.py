"""Capture and validate a Tencent end-of-day quote snapshot for a frozen universe."""

import argparse
from collections import Counter
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
from time import sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen


SHANGHAI = timezone(timedelta(hours=8))
QUOTE_URL = "https://qt.gtimg.cn/q="
HEADERS = {"Referer": "https://gu.qq.com/", "User-Agent": "Mozilla/5.0 QTrade-readonly-EOD-pilot"}
SYMBOL = re.compile(r"(?:SH|SZ)[0-9]{6}")
QUOTE_LINE = re.compile(r'v_((?:sh|sz)[0-9]{6})="([^"\r\n]*)";')
ST_NAME = re.compile(r"^(?:(?:XD|XR|DR)\s*)?\*?ST", re.ASCII | re.IGNORECASE)
NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")
MAX_BODY = 512 * 1024
BENCHMARK = "SH510300"
CLOSE = time(15)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    # Publish the completed JSON only after all of its bytes are available.
    if path.exists():
        raise FileExistsError(path)
    pending = path.with_suffix(".pending")
    with pending.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    pending.rename(path)


def load_symbols(manifest_path):
    body = manifest_path.read_bytes()
    instruments = json.loads(body)["instruments"]
    if (
        not isinstance(instruments, list)
        or not instruments
        or any(not isinstance(symbol, str) or not SYMBOL.fullmatch(symbol) for symbol in instruments)
        or len(set(instruments)) != len(instruments)
        or BENCHMARK in instruments
    ):
        raise ValueError("expected an explicit, unique SH/SZ stock universe, excluding the ETF")
    return sorted(instruments + [BENCHMARK]), sha256(body)


def number(value):
    return Decimal(value) if NUMBER.fullmatch(value) else None


def positive(value):
    amount = number(value)
    return value if amount is not None and amount > 0 else None


def parse_batch(body, requested, session, observed_at, raw_file, raw_sha256):
    """Keep absent and zero-trade symbols explicit without declaring suspension."""
    metadata = {"observed_at": observed_at.isoformat(), "raw_file": raw_file, "raw_sha256": raw_sha256}
    quotes = {
        symbol: {**metadata, "quote_state": "UNAVAILABLE", "is_st": None, "tradestatus": None}
        for symbol in requested
    }
    seen = set()
    for line in body.decode("gb18030").splitlines():
        if not line.strip():
            continue
        match = QUOTE_LINE.fullmatch(line.strip())
        if not match:
            raise ValueError("unexpected Tencent quote wrapper")
        symbol = match[1].upper()
        if symbol not in quotes or symbol in seen:
            raise ValueError("duplicate or unsolicited Tencent symbol")
        seen.add(symbol)
        quotes[symbol].update(parse_quote(symbol, match[2].split("~"), session, observed_at))
    return quotes


def parse_quote(symbol, fields, session, observed_at):
    if len(fields) < 83 or fields[2] != symbol[2:] or fields[82] != "CNY":
        return {"quote_state": "INVALID_IDENTITY_OR_FIELDS"}
    name = fields[1].strip()
    try:
        if not re.fullmatch(r"[0-9]{14}", fields[30]):
            raise ValueError("invalid local market timestamp")
        quote_at = datetime.strptime(fields[30], "%Y%m%d%H%M%S").replace(tzinfo=SHANGHAI)
    except ValueError:
        return {"name": name, "quote_state": "INVALID_QUOTE_TIME"}
    quote = {
        "name": name,
        "quote_at": quote_at.isoformat(),
        "venue_quote_code": fields[60],
        "vendor_flag_84": fields[84] if len(fields) > 84 else None,
        "limit_up": positive(fields[47]),
        "limit_down": positive(fields[48]),
    }
    if quote_at.date() != session or quote_at > observed_at:
        return {**quote, "quote_state": "WRONG_SESSION_OR_FUTURE"}
    volume = number(fields[6])
    if volume == 0:
        return {**quote, "quote_state": "NO_TRADE_OR_INACTIVE_UNKNOWN"}
    if quote_at.time() < CLOSE:
        return {**quote, "quote_state": "PRE_CLOSE"}
    combined = fields[35].split("/")
    values = {name: positive(fields[index]) for name, index in {
        "open": 5, "high": 33, "low": 34, "close": 3, "preclose": 4,
    }.items()}
    if (
        not name
        or len(combined) != 3
        or volume is None
        or volume != volume.to_integral_value()
        or not (number(combined[1]) == volume == number(fields[36]))
        or number(combined[0]) != number(fields[3])
        or positive(combined[2]) is None
        or None in values.values()
    ):
        return {**quote, "quote_state": "INVALID_TRADE_FIELDS"}
    opening, high, low, closing = (Decimal(values[key]) for key in ("open", "high", "low", "close"))
    if not low <= min(opening, closing) <= max(opening, closing) <= high:
        return {**quote, "quote_state": "INCONSISTENT_OHLC"}
    return {
        **quote, **values,
        "volume_lots": fields[6],
        "volume_shares_rounded": int(volume * 100),
        "amount_cny": combined[2],
        "is_st": "1" if ST_NAME.match(name) else "0",
        "tradestatus": "1",
        "quote_state": "OBSERVED_TRADE",
    }


def fetch_batch(symbols):
    url = QUOTE_URL + ",".join(symbol.lower() for symbol in symbols)
    start = datetime.now(timezone.utc)
    status, failure, body = None, None, b""
    try:
        with urlopen(Request(url, headers=HEADERS), timeout=12) as response:
            status, body = response.status, response.read(MAX_BODY + 1)
    except HTTPError as error:
        status, failure = error.code, type(error).__name__
        with error as response:
            body = response.read(MAX_BODY + 1)
    except OSError as error:
        failure = type(error).__name__
    return body, {
        "url": url,
        "requested_at": start.isoformat(),
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "http_status": status,
        "error_type": failure,
        "response_exceeded_byte_bound": len(body) > MAX_BODY,
    }


def collect(session, manifest, output, batch_size):
    symbols, universe_sha256 = load_symbols(manifest)
    started_at = datetime.now(timezone.utc)
    if started_at < datetime.combine(session, CLOSE, SHANGHAI):
        raise ValueError("requested session close is still in the future")
    output.mkdir(parents=True, exist_ok=False)
    (output / "raw").mkdir()
    quotes, batches = {}, []
    for offset in range(0, len(symbols), batch_size):
        requested = symbols[offset:offset + batch_size]
        body, receipt = fetch_batch(requested)
        raw_file = f"raw/quotes-{len(batches) + 1:03d}.gb18030"
        with (output / raw_file).open("xb") as stream:
            stream.write(body)
        receipt.update(raw_file=raw_file, sha256=sha256(body), size=len(body), requested=requested)
        usable = receipt["http_status"] == 200 and not receipt["response_exceeded_byte_bound"]
        try:
            rows = parse_batch(
                body if usable else b"", requested, session, datetime.fromisoformat(receipt["observed_at"]),
                raw_file, receipt["sha256"],
            )
        except ValueError as error:
            receipt["parser_error"] = str(error)
            rows = parse_batch(b"", requested, session, datetime.fromisoformat(receipt["observed_at"]),
                               raw_file, receipt["sha256"])
        quotes.update(rows)
        receipt["quote_states"] = dict(Counter(row["quote_state"] for row in rows.values()))
        batches.append(receipt)
        if receipt["http_status"] in (401, 403, 429):
            break
        sleep(0.15)
    # Any unissued batch is distinguishable from an issued one with missing quote rows.
    for symbol in symbols:
        quotes.setdefault(symbol, {"quote_state": "NOT_REQUESTED", "is_st": None, "tradestatus": None})
    document = {
        "schema_version": "qtrade.tencent-close-candidate.v1",
        "session": session.isoformat(),
        "started_at": started_at.isoformat(),
        "observed_at": batches[-1]["observed_at"],
        "universe_manifest_sha256": universe_sha256,
        "source": "TENCENT_RAW_CLOSE_QUOTE",
        "expected_symbols": len(symbols),
        "quote_states": dict(Counter(row["quote_state"] for row in quotes.values())),
        "batches": batches,
        "quotes": quotes,
    }
    write_json(output / "quote-candidate.json", document)
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=date.fromisoformat)
    parser.add_argument("--universe-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=100, choices=range(1, 151), metavar="1..150")
    args = parser.parse_args()
    candidate = collect(args.session, args.universe_manifest, args.output, args.batch_size)
    print(json.dumps({key: candidate[key] for key in ("session", "observed_at", "expected_symbols", "quote_states")}))
    if candidate["quotes"][BENCHMARK]["quote_state"] != "OBSERVED_TRADE":
        return 1
    return int(any(batch["http_status"] != 200 or "parser_error" in batch for batch in candidate["batches"]))


if __name__ == "__main__":
    raise SystemExit(main())
