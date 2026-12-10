"""Cross-check SH510300 against its accepted anchor and save quote evidence."""

import argparse
import csv
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from collect_tencent_quotes import BENCHMARK, SHANGHAI, sha256, write_json


YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/510300.SS"
TENCENT_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param="
PRICE_KEYS = ("open", "high", "low", "close")
MAX_BODY = 512 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def capture(url, path, headers):
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 QTrade-readonly-EOD-pilot", **headers})
    requested_at = datetime.now(timezone.utc).isoformat()
    with urlopen(request, timeout=15) as response:
        status, body = response.status, response.read(MAX_BODY + 1)
    observed_at = datetime.now(timezone.utc).isoformat()
    require(len(body) <= MAX_BODY, "response exceeds byte bound")
    with path.open("xb") as stream:
        stream.write(body)
    receipt = {
        "url": url, "raw_file": path.name, "sha256": sha256(body), "size": len(body),
        "requested_at": requested_at, "observed_at": observed_at, "http_status": status,
    }
    write_json(path.with_suffix(".receipt.json"), receipt)
    require(status == 200, "unexpected HTTP status")
    return json.loads(body, parse_float=Decimal), receipt


def unix_midnight(day):
    return int(datetime.combine(day, time(), SHANGHAI).timestamp())


def local_time(epoch):
    return datetime.fromtimestamp(epoch, SHANGHAI)


def quoted_price(value):
    require(isinstance(value, (int, Decimal)) and not isinstance(value, bool) and value > 0,
            "missing or nonpositive Yahoo price")
    value = Decimal(value)
    price = value.quantize(Decimal("0.001"))
    require(abs(value - price) < Decimal("0.000001"), "Yahoo price exceeds float precision tolerance")
    return price


def yahoo_rows(payload, previous, session):
    chart = payload["chart"]
    require(chart["error"] is None and len(chart["result"]) == 1, "Yahoo chart error or ambiguous symbol")
    record = chart["result"][0]
    meta = record["meta"]
    require((meta["symbol"], meta["currency"], meta["exchangeTimezoneName"]) ==
            ("510300.SS", "CNY", "Asia/Shanghai"), "Yahoo market identity mismatch")
    require(local_time(meta["regularMarketTime"]).date() == session, "Yahoo market metadata was stale")
    epochs = record["timestamp"]
    require(tuple(local_time(epoch).date() for epoch in epochs) == (previous, session),
            "Yahoo chart dates do not match the two frozen sessions")
    indicator, = record["indicators"]["quote"]
    adjusted, = record["indicators"]["adjclose"]
    require(all(len(indicator[key]) == 2 for key in (*PRICE_KEYS, "volume")) and len(adjusted["adjclose"]) == 2,
            "Yahoo chart column length mismatch")
    rows = {}
    for index, day in enumerate((previous, session)):
        volume = indicator["volume"][index]
        require(type(volume) is int and volume > 0, "Yahoo volume is not a positive integer share count")
        raw = {key: quoted_price(indicator[key][index]) for key in PRICE_KEYS}
        adjusted_close = adjusted["adjclose"][index]
        require(type(adjusted_close) in (int, Decimal) and adjusted_close > 0, "Yahoo adjusted close missing")
        rows[day] = {**raw, "volume": volume, "adjustment_ratio": Decimal(adjusted_close) / indicator["close"][index]}
    require(meta["regularMarketVolume"] == rows[session]["volume"], "Yahoo chart and metadata volume disagree")
    require(not any(record.get("events", {}).values()), "Yahoo has a cash distribution or split in the interval")
    return rows


def tencent_days(payload, previous, session):
    require(payload["code"] == 0, "Tencent historical raw chart failed")
    source = payload["data"]["sh510300"]
    rows = source["day"]
    require(tuple(row[0] for row in rows) == (previous.isoformat(), session.isoformat()),
            "Tencent chart dates do not match the two frozen sessions")
    result = {}
    for market_day, opening, closing, high, low, lots, *_ in rows:
        result[date.fromisoformat(market_day)] = {
            "open": Decimal(opening), "high": Decimal(high), "low": Decimal(low), "close": Decimal(closing),
            "volume_shares_rounded": Decimal(lots) * 100,
        }
    return result


def read_anchor(path, previous):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        matches = [row for row in csv.DictReader(stream) if row["symbol"] == "510300.SH"]
    require(len(matches) == 1 and matches[0]["date"] == previous.isoformat(), "ETF anchor day mismatch")
    return matches[0]


def require_matching_prices(left, right, label):
    require(all(Decimal(left[key]) == Decimal(right[key]) for key in PRICE_KEYS), label + " OHLC mismatch")


def collect_etf(session, previous, anchor_path, tencent_path, output):
    require(previous < session, "the comparison session must precede the collection session")
    anchor = read_anchor(anchor_path, previous)
    quote_bytes = tencent_path.read_bytes()
    snapshot = json.loads(quote_bytes)
    quote = snapshot["quotes"][BENCHMARK]
    require(snapshot["session"] == session.isoformat() and quote["quote_state"] == "OBSERVED_TRADE",
            "Tencent ETF quote is not an observed close for the requested session")
    raw_path = tencent_path.parent / quote["raw_file"]
    require(sha256(raw_path.read_bytes()) == quote["raw_sha256"], "Tencent snapshot raw hash mismatch")
    output.mkdir(parents=True, exist_ok=False)
    query = urlencode({
        "period1": unix_midnight(previous), "period2": unix_midnight(session + timedelta(days=1)),
        "interval": "1d", "events": "div,splits,capitalGains",
    })
    yahoo, yahoo_receipt = capture(YAHOO_URL + "?" + query, output / "yahoo-daily.json", {})
    tencent, tencent_receipt = capture(
        f"{TENCENT_URL}sh510300,day,{previous},{session},10,",
        output / "tencent-raw-daily.json", {"Referer": "https://gu.qq.com/"},
    )
    yahoo_prices = yahoo_rows(yahoo, previous, session)
    tencent_prices = tencent_days(tencent, previous, session)
    old, new = yahoo_prices[previous], yahoo_prices[session]
    require_matching_prices(old, anchor, "Yahoo and accepted ETF anchor")
    require_matching_prices(new, quote, "Yahoo and closing Tencent snapshot")
    for day in (previous, session):
        require_matching_prices(yahoo_prices[day], tencent_prices[day], "Yahoo and dated Tencent raw chart")
        require(abs(yahoo_prices[day]["volume"] - tencent_prices[day]["volume_shares_rounded"]) <= 50,
                "dated Tencent and Yahoo volume disagree outside nearest-lot precision")
    require(old["volume"] == int(anchor["volume"]), "Yahoo anchor share volume differs from accepted close")
    require(abs(new["volume"] - int(quote["volume_shares_rounded"])) <= 50,
            "Tencent snapshot and Yahoo volume disagree outside nearest-lot precision")
    require(Decimal(quote["preclose"]) == old["close"], "ETF previous-close reference changed")
    require(old["adjustment_ratio"] == new["adjustment_ratio"], "Yahoo ETF adjustment ratio changed")
    require(Decimal(anchor["hfq_close"]) > 0 and old["close"] > 0, "invalid accepted ETF HFQ anchor")
    factor = Decimal(anchor["hfq_close"]) / old["close"]
    observed_at = max(quote["observed_at"], yahoo_receipt["observed_at"], tencent_receipt["observed_at"])
    result = {
        "schema_version": "qtrade.free-etf-close-candidate.v1",
        "session": session.isoformat(), "previous_session": previous.isoformat(), "symbol": BENCHMARK,
        "observed_at": observed_at, "quote_at": quote["quote_at"], "tradestatus": quote["tradestatus"],
        "open": str(new["open"]), "high": str(new["high"]), "low": str(new["low"]),
        "close": str(new["close"]), "preclose": quote["preclose"],
        "volume": new["volume"], "amount_cny": quote["amount_cny"],
        "turnover_precision_cny": "1", "factor": str(factor),
        **{f"hfq_{key}": str(new[key] * factor) for key in PRICE_KEYS},
        "adjustment_basis": "ACCEPTED_ANCHOR_FACTOR_WITH_UNCHANGED_YAHOO_RATIO_AND_TENCENT_PREVIOUS_CLOSE",
        "historical_pit_certified": False,
        "evidence": {
            "accepted_anchor_sha256": sha256(anchor_path.read_bytes()), "previous_raw_close": str(old["close"]),
            "previous_hfq_close": anchor["hfq_close"], "previous_exact_volume": old["volume"],
            "previous_yahoo_adjustment_ratio": str(old["adjustment_ratio"]),
            "current_yahoo_adjustment_ratio": str(new["adjustment_ratio"]),
            "tencent_snapshot_sha256": sha256(quote_bytes), "tencent_snapshot_raw_sha256": quote["raw_sha256"],
            "tencent_raw_chart": tencent_receipt, "yahoo_daily_chart": yahoo_receipt,
        },
    }
    write_json(output / "etf-candidate.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=date.fromisoformat)
    parser.add_argument("--previous", required=True, type=date.fromisoformat)
    parser.add_argument("--anchor", required=True, type=Path)
    parser.add_argument("--tencent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = collect_etf(args.session, args.previous, args.anchor, args.tencent, args.output)
    print(json.dumps({key: result[key] for key in ("session", "quote_at", "observed_at", "close", "volume", "factor")}))


if __name__ == "__main__":
    main()
