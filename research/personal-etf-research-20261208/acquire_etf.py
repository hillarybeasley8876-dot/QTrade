"""Capture and reconcile Sina public raw ETF data, cash rights, and Tencent check bars."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from threading import Lock
import time
from urllib.request import Request, urlopen

from akshare.fund.fund_etf_sina import hk_js_decode, py_mini_racer
import pandas as pd


ASOF = "2026-12-07"
FIRST = "2016-10-24"
SOURCE = "https://finance.sina.com.cn/realstock/company"
PAY = "https://stock.finance.sina.com.cn/fundInfo/view/FundInfo_JJFH.php?symbol="
TENCENT = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param="
DECODE_LOCK = Lock()
DECODER = None


def capture(path, url):
    if path.exists() and path.with_suffix(path.suffix + ".json").exists():
        body = path.read_bytes()
        receipt = json.loads(path.with_suffix(path.suffix + ".json").read_text())
        if sha256(body).hexdigest() != receipt["sha256"] or url != receipt["url"]:
            raise ValueError(f"Source capture changed: {path.name}")
        return body
    request = Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn/"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=13) as response:
                body = response.read()
            if not body:
                raise ValueError("Empty HTTP response")
            path.write_bytes(body)
            path.with_suffix(path.suffix + ".json").write_text(json.dumps({
                "url": url, "observed_at": datetime.now(timezone.utc).isoformat(),
                "sha256": sha256(body).hexdigest(), "size": len(body)}, indent=2) + "\n")
            return body
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def bars_from_sina(body):
    content = body.decode("ascii", errors="ignore")
    match = re.search(r'var\s+KLC_(?:K2|KL)_\w+\s*=\s*"([A-Za-z0-9+/=]+)"', content)
    if not match:
        raise ValueError("Sina encoded daily field absent")
    with DECODE_LOCK:
        raw = pd.DataFrame(DECODER.call("d", match[1]))
    raw["date"] = pd.to_datetime(raw["date"], utc=True).dt.strftime("%Y-%m-%d")
    keys = ["open", "high", "low", "close", "volume"]
    raw[keys] = raw[keys].apply(pd.to_numeric, errors="raise")
    if "amount" in raw:
        raw["amount"] = pd.to_numeric(raw["amount"], errors="coerce")
    else:
        raw["amount"] = float("nan")
    return raw[["date", *keys, "amount"]].sort_values("date")


def cash_events(factors_body, payments, calendar):
    text = factors_body.decode("ascii", errors="ignore")
    start = text.index("{")
    j, _ = json.JSONDecoder().raw_decode(text[start:])
    factors = sorted(j["data"], key=lambda x: x["d"])
    if len(factors) != int(j["total"]):
        raise ValueError("Incomplete cumulative rights series")
    events = []
    split_sessions = []
    preceding_cash, last_scale = 0., 1.
    for row in factors:
        day, cum_cash, scale = row["d"], float(row["u"]), float(row["s"])
        per_share = round(cum_cash - preceding_cash, 8)
        is_change = abs(scale - last_scale) > 1e-10
        preceding_cash, last_scale = cum_cash, scale
        if not FIRST <= day <= ASOF or (abs(per_share) < 1e-8 and not is_change):
            continue
        if is_change:
            split_sessions.append(day)
        if not per_share:
            continue
        if per_share < 0:
            raise ValueError(f"Revised dividend requires separate review: {day}")
        if day not in calendar or calendar.index(day) == 0:
            raise ValueError(f"Unknown cash-action trading session {day}")
        registered = calendar[calendar.index(day) - 1]
        recorded = payments.get(day)
        if recorded and (abs(per_share - recorded.cash_per_unit) > 0.000001 or recorded.record != registered
                         or recorded.pay < day):
            raise ValueError(f"Conflicting payment for {registered}/{day} {per_share}")
        events.append({"record": registered, "ex": day, "pay": recorded.pay if recorded else None,
                       "cash_per_unit": per_share, "source": recorded.source if recorded else None})
    return events, split_sessions


def collect(row, output, calendar, payments):
    symbol = row.symbol
    raw_dir = output / "raw" / symbol
    raw_dir.mkdir(parents=True, exist_ok=True)
    result = {"symbol": symbol, "category": row.category, "exposure": row.exposure}
    try:
        bars = bars_from_sina(capture(raw_dir / "daily.js", f"{SOURCE}/{symbol}/hisdata_klc2/klc_kl.js"))
        if bars["date"].duplicated().any() or bars.empty:
            raise ValueError("Empty or duplicate daily data")
        start = bars["date"].iloc[0]
        bars = bars.loc[bars["date"].between(FIRST, ASOF)].set_index("date")
        cols = ["open", "high", "low", "close"]
        valid = bars[cols].gt(0).all(axis=1) & bars["volume"].ge(0)
        valid &= bars["low"].le(bars[["open", "close"]].min(axis=1))
        valid &= bars["high"].ge(bars[["open", "close"]].max(axis=1))
        if not valid.all() or not set(bars.index).issubset(calendar):
            raise ValueError("Invalid market bars or calendar dates")
        if bars.empty or bars.index[-1] != ASOF:
            raise ValueError("Incomplete terminal coverage")
        check = json.loads(capture(raw_dir / "qq.json", f"{TENCENT}{symbol},day,2025-01-01,{ASOF},640,"))
        q = pd.DataFrame([a[:6] for a in check["data"][symbol]["day"]],
                         columns=["date", "open", "close", "high", "low", "volume"]).set_index("date")
        match = bars[cols].join(q[cols].astype(float), how="inner", rsuffix="_qq")
        if len(match) < 20:
            raise ValueError("Raw cross-check sample too small")
        divergent = (match[cols].to_numpy() - match[[x + "_qq" for x in cols]].to_numpy())
        bad = (abs(divergent) > .00101).any(axis=1)
        if bad.mean() > .02:
            raise ValueError(f"Raw cross-check too divergent, {int(bad.sum())}/{len(match)}")
        events, splits = cash_events(capture(raw_dir / "rights.js", f"{SOURCE}/{symbol}/hfq.js"),
                                     payments, calendar)
        terminal = set(bars.index)
        if any(row["ex"] not in terminal or row["record"] not in terminal for row in events):
            raise ValueError("Rights window is missing a raw market mark")
        bars["amount_is_proxy"] = ~bars["amount"].gt(0)
        bars["amount"] = bars["amount"].where(bars["amount"].gt(0), bars["volume"] * bars["close"])
        bars.to_parquet(output / f"{symbol}.parquet")
        uncertain = [item["ex"] for item in events if item["pay"] is None]
        result.update(first_original_bar=start, observations=len(bars), asof=ASOF,
                      missing_sessions=len(set(calendar[calendar.index(bars.index[0]):]) - terminal),
                      cross_checked=len(match), cross_differing=int(bad.sum()), cash_events=events,
                      split_sessions=splits, unconfirmed_pay_sessions=uncertain,
                      amount_proxy_rows=int(bars["amount_is_proxy"].sum()), status="ADMITTED_RESEARCH")
    except (OSError, KeyError, TypeError, ValueError, IndexError) as exc:
        result.update(status="EXCLUDED_DATA", reason=f"{type(exc).__name__}: {exc}")
    print(result["symbol"], result["status"], result.get("reason", result.get("observations")), flush=True)
    return result


def main():
    global DECODER
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("universe", type=Path)
    cli.add_argument("calendar", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--payments", type=Path, default=Path("dividend_payments.csv"))
    args = cli.parse_args()
    calendar = json.loads(args.calendar.read_bytes())
    if sorted(set(calendar)) != calendar or calendar[-1] != ASOF:
        raise ValueError("Unexpected accepted calendar")
    args.output.mkdir(parents=True, exist_ok=True)
    scope = pd.read_csv(args.universe)
    payments = pd.read_csv(args.payments)
    by_symbol = {key: {entry.ex: entry for entry in rows.itertuples(index=False)}
                 for key, rows in payments.groupby("symbol")}
    DECODER = py_mini_racer.MiniRacer()
    DECODER.eval(hk_js_decode)
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(lambda row: collect(row, args.output, calendar, by_symbol.get(row.symbol, {})),
                                scope.itertuples(index=False)))
    report = {"scope": "FIXED_OBSERVED_EXPOSURE_BASKET_RESEARCH_ONLY",
              "historical_point_in_time_certified": False, "complete_listing_census": False,
              "calendar_sha256": sha256(args.calendar.read_bytes()).hexdigest(),
              "universe_sha256": sha256(args.universe.read_bytes()).hexdigest(),
              "payments_sha256": sha256(args.payments.read_bytes()).hexdigest(), "funds": results}
    (args.output / "coverage.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
