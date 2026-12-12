"""Automated incremental daily stock & 19-ETF market updater with multi-source verification.

Solves QTrade's daily data-collection bottleneck:
1. Bootstraps historical RAW + HFQ stock bars and 19-ETF RAW + dividend total-return bars.
2. On daily runs, fetches ONLY missing sessions (`last_date + 1 -> today`) using fast
   Tencent FQKline JSON (`web.ifzq.gtimg.cn`) + Sina corporate-action/dividend rights
   (`hfq.js`), automatically triggering full HFQ re-anchoring only for symbols whose
   ex-dividend/split factor changed.
3. Enforces post-close timestamp safety (never admits partial pre-15:00 Shanghai bars
   for today's session), OHLC invariants, deduplication, and SHA-256 verified GCS sync.
"""

from __future__ import annotations

import json
import math
import threading
import time as _time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from qtrade.research.etf_30k_strategy import PERSONAL_19_ETF_UNIVERSE
from qtrade.research.gcs_object_store import GCSResearchStore
from qtrade.research.strategy_optimization import assert_simulation_safety

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
TENCENT_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param="
TENCENT_BATCH_QUOTE_URL = "https://qt.gtimg.cn/q="
SINA_HFQ_RIGHTS_URL = "https://finance.sina.com.cn/realstock/company/{symbol}/hfq.js"
HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 QTrade-Research-Updater",
    "Referer": "https://finance.sina.com.cn/",
}


def effective_closed_date(now_shanghai: datetime | None = None) -> str:
    """Return the latest date whose 15:05 Shanghai daily close has already passed."""
    now = now_shanghai or datetime.now(SHANGHAI_TZ)
    now = now.replace(tzinfo=SHANGHAI_TZ) if now.tzinfo is None else now.astimezone(SHANGHAI_TZ)
    cutoff_day = now.date() if now.time() >= time(15, 5) else (now.date() - timedelta(days=1))
    return cutoff_day.isoformat()


_TLS_SESSION = threading.local()


def _get_thread_session() -> requests.Session:
    sess = getattr(_TLS_SESSION, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        sess.headers.update(HTTP_HEADERS)
        _TLS_SESSION.session = sess
    return sess


def _http_get_text(url: str, timeout: int = 15, retries: int = 4) -> str:
    last_err: Exception | None = None
    sess = _get_thread_session()
    for attempt in range(max(1, retries)):
        try:
            resp = sess.get(url, timeout=timeout)
            resp.raise_for_status()
            resp.encoding = "utf-8"
            return resp.text
        except Exception as exc:
            last_err = exc
            # Reset pooled socket on TLS/EOF errors before backoff retry
            _TLS_SESSION.session = None
            sess = _get_thread_session()
            if attempt + 1 < retries:
                _time.sleep(0.35 * (2**attempt))
    # Final stdlib urlopen fallback (also keeps monkeypatch compatibility in unit tests)
    req = Request(url, headers=HTTP_HEADERS)
    try:
        with urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="ignore")
    except Exception as fallback_exc:
        if last_err is not None:
            raise last_err from fallback_exc
        raise


def fetch_tencent_batch_close_quotes(
    symbols: list[str], *, batch_size: int = 70
) -> dict[str, dict[str, Any]]:
    """Fetch post-close daily quotes for up to thousands of symbols in ~40 HTTP batch calls.

    Returns exact exchange `open`, `high`, `low`, `close`, `preclose`, `volume` (shares),
    exact RMB `amount`, official `limit_up` & `limit_down`, and live `is_st` status,
    admitting ONLY confirmed post-close (`>= 15:00` Shanghai) session quotes.
    """
    out: dict[str, dict[str, Any]] = {}
    if not symbols:
        return out
    sess = _get_thread_session()
    for start_i in range(0, len(symbols), batch_size):
        chunk = symbols[start_i : start_i + batch_size]
        url = TENCENT_BATCH_QUOTE_URL + ",".join(chunk)
        text = ""
        for attempt in range(3):
            try:
                resp = sess.get(url, timeout=15)
                resp.raise_for_status()
                resp.encoding = "gbk"
                text = resp.text
                break
            except Exception:
                if attempt < 2:
                    _time.sleep(0.3 * (attempt + 1))
        if not text:
            continue
        for line in text.splitlines():
            line = line.strip()
            if '="' not in line or "~" not in line:
                continue
            lhs, rhs = line.split('="', 1)
            sym = lhs.replace("v_", "").strip().lower()
            parts = rhs.rstrip('";').split("~")
            if len(parts) < 49:
                continue
            ts_raw = parts[30].strip()
            if len(ts_raw) < 12 or not ts_raw[:12].isdigit():
                continue
            q_date = f"{ts_raw[:4]}-{ts_raw[4:6]}-{ts_raw[6:8]}"
            q_hhmm = ts_raw[8:12]
            if q_hhmm < "1500":
                continue
            try:
                cl = float(parts[3])
                pre = float(parts[4])
                op = float(parts[5])
                vol_lots = float(parts[6])
                hi = float(parts[33])
                lo = float(parts[34])
                amt_cny = (
                    float(parts[35].split("/")[2])
                    if ("/" in parts[35] and len(parts[35].split("/")) >= 3)
                    else float(parts[37] or 0.0) * 10000.0
                )
                lu = float(parts[47]) if parts[47] else np.nan
                ld = float(parts[48]) if parts[48] else np.nan
            except ValueError:
                continue
            name_str = parts[1].strip()
            is_st_flag = ("ST" in name_str.upper()) or ("退" in name_str)
            suspended = op <= 0 or cl <= 0 or vol_lots <= 0
            out[sym] = {
                "date": q_date,
                "symbol": sym,
                "name": name_str,
                "raw_open": op if not suspended else np.nan,
                "raw_high": hi if not suspended else np.nan,
                "raw_low": lo if not suspended else np.nan,
                "raw_close": cl if not suspended else np.nan,
                "preclose": pre if pre > 0 else np.nan,
                "volume": vol_lots * 100.0 if not suspended else 0.0,
                "amount": amt_cny if not suspended else 0.0,
                "limit_up": lu if (math.isfinite(lu) and lu > 0) else np.nan,
                "limit_down": ld if (math.isfinite(ld) and ld > 0) else np.nan,
                "is_st": is_st_flag,
                "suspended": suspended,
            }
    return out


def fetch_tencent_raw_daily(
    symbol: str, start_date: str, end_date: str, max_bars: int = 640
) -> pd.DataFrame:
    """Fetch lightweight pure-JSON unadjusted daily OHLCV bars from Tencent Finance."""
    url = f"{TENCENT_KLINE_URL}{symbol},day,{start_date},{end_date},{max_bars},"
    payload = json.loads(_http_get_text(url))
    sym_block = (payload.get("data") or {}).get(symbol) or {}
    raw_rows = sym_block.get("day") or sym_block.get("qfqday") or []
    if not raw_rows:
        return pd.DataFrame()
    records = []
    for item in raw_rows:
        if len(item) < 6:
            continue
        d_str = str(item[0])
        if not (start_date <= d_str <= end_date):
            continue
        op, cl, hi, lo, vol_lots = (
            float(item[1]),
            float(item[2]),
            float(item[3]),
            float(item[4]),
            float(item[5]),
        )
        if min(op, cl, hi, lo) <= 0 or vol_lots < 0:
            continue
        if not (lo - 1e-4 <= min(op, cl) and max(op, cl) <= hi + 1e-4):
            continue
        vol_shares = vol_lots * 100.0
        records.append(
            {
                "date": d_str,
                "symbol": symbol,
                "raw_open": op,
                "raw_high": hi,
                "raw_low": lo,
                "raw_close": cl,
                "volume": vol_shares,
                "amount": vol_shares * ((op + cl + hi + lo) / 4.0),
            }
        )
    return pd.DataFrame(records)


def fetch_sina_cash_and_split_rights(symbol: str) -> list[dict[str, Any]]:
    """Parse Sina cumulative cash dividend (`u`) and split scale (`s`) events from hfq.js."""
    try:
        text = _http_get_text(SINA_HFQ_RIGHTS_URL.format(symbol=symbol))
        idx = text.find("{")
        if idx < 0:
            return []
        obj, _ = json.JSONDecoder().raw_decode(text[idx:])
        data = sorted(obj.get("data") or [], key=lambda x: x["d"])
    except Exception:
        return []

    events: list[dict[str, Any]] = []
    prev_u = 0.0
    prev_s = 1.0
    for row in data:
        day = str(row["d"])
        u = float(row.get("u", 0.0))
        s = float(row.get("s", 1.0))
        cash_delta = round(u - prev_u, 6)
        split_changed = abs(s - prev_s) > 1e-8
        step_scale = round(s / prev_s, 6) if prev_s > 0 else s
        prev_u, prev_s = u, s
        if abs(cash_delta) > 1e-7 or split_changed:
            events.append(
                {
                    "date": day,
                    "cash_per_unit": max(0.0, cash_delta),
                    "split_changed": split_changed,
                    "scale": step_scale,
                }
            )
    return events


def _fetch_tencent_split_ratio(symbol: str, prev_date: str, split_date: str) -> float | None:
    """Resolve exact SSE/SZSE ETF unit split multiplier via Tencent HFQ."""
    try:
        u_raw = f"{TENCENT_KLINE_URL}{symbol},day,{prev_date},{split_date},10,"
        u_hfq = f"{TENCENT_KLINE_URL}{symbol},day,{prev_date},{split_date},10,hfq"
        p_raw = json.loads(_http_get_text(u_raw))
        p_hfq = json.loads(_http_get_text(u_hfq))
        r_rows = ((p_raw.get("data") or {}).get(symbol) or {}).get("day") or []
        h_rows = ((p_hfq.get("data") or {}).get(symbol) or {}).get("hfqday") or []
        raw_map = {str(x[0]): x for x in r_rows if len(x) >= 5}
        hfq_map = {str(x[0]): x for x in h_rows if len(x) >= 5}
        if prev_date not in raw_map or split_date not in raw_map:
            return None
        if prev_date not in hfq_map or split_date not in hfq_map:
            return None
        r_prev, r_curr = raw_map[prev_date], raw_map[split_date]
        h_prev, h_curr = hfq_map[prev_date], hfq_map[split_date]
        # Tencent ETF hfq = raw * cum_split_scale + cum_cash_div; bar range cancels cum_cash_div!
        r_rng_prev = float(r_prev[3]) - float(r_prev[4])
        r_rng_curr = float(r_curr[3]) - float(r_curr[4])
        h_rng_prev = float(h_prev[3]) - float(h_prev[4])
        h_rng_curr = float(h_curr[3]) - float(h_curr[4])
        if r_rng_prev > 1e-4 and r_rng_curr > 1e-4 and h_rng_prev > 1e-4 and h_rng_curr > 1e-4:
            scale_prev = h_rng_prev / r_rng_prev
            scale_curr = h_rng_curr / r_rng_curr
            ratio = scale_curr / scale_prev
            if 0.10 <= ratio <= 10.0:
                return round(ratio, 6)
        # Fallback to open/close ratio when bar range is flat
        ratio_fb = (float(h_curr[1]) / float(r_curr[1])) / (float(h_prev[2]) / float(r_prev[2]))
        return round(ratio_fb, 6) if 0.10 <= ratio_fb <= 10.0 else None
    except Exception:
        return None


def _fetch_full_etf_history(symbol: str, start_date: str, end_date: str) -> pd.DataFrame | None:
    """Bootstrap full ETF daily history from AkShare Sina + Sina cash dividends + Tencent splits."""
    import akshare as ak

    df = ak.fund_etf_hist_sina(symbol=symbol)
    if df is None or df.empty:
        return None
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = (
        df[(df["date"] >= start_date) & (df["date"] <= end_date)]
        .sort_values("date")
        .reset_index(drop=True)
    )
    if df.empty:
        return None

    rights = fetch_sina_cash_and_split_rights(symbol)
    cash_map = {e["date"]: float(e["cash_per_unit"]) for e in rights if not e["split_changed"]}
    split_map = {
        e["date"]: float(e["scale"])
        for e in rights
        if e["split_changed"] and float(e["scale"]) > 0
    }

    raw_c = df["close"].astype(float)
    raw_o = df["open"].astype(float)
    raw_h = df["high"].astype(float)
    raw_l = df["low"].astype(float)
    cash_s = df["date"].map(lambda d: cash_map.get(d, 0.0)).astype(float)

    # Detect ETF unit splits/consolidations (`|open/prev_close - 1| > 0.21`) omitted by Sina hfq.js
    split_mult = np.ones(len(df), dtype=float)
    dates_arr = df["date"].astype(str).to_numpy()
    ro_arr = raw_o.to_numpy(dtype=float)
    rc_arr = raw_c.to_numpy(dtype=float)
    cd_arr = cash_s.to_numpy(dtype=float)
    for idx_i in range(1, len(df)):
        d_cur = str(dates_arr[idx_i])
        if d_cur in split_map:
            split_mult[idx_i] = split_map[d_cur]
            continue
        prev_px = rc_arr[idx_i - 1]
        if prev_px > 0 and abs((ro_arr[idx_i] + cd_arr[idx_i]) / prev_px - 1.0) > 0.21:
            q_ratio = _fetch_tencent_split_ratio(symbol, str(dates_arr[idx_i - 1]), d_cur)
            if q_ratio is not None and abs(q_ratio - 1.0) > 0.15:
                split_mult[idx_i] = q_ratio

    # Total-return cumulative series incorporating BOTH cash dividends and unit splits
    prev_c = raw_c.shift(1)
    split_s = pd.Series(split_mult, index=df.index, dtype=float)
    step_mult = ((raw_c * split_s + cash_s) / prev_c).fillna(1.0)
    tr_factor = step_mult.cumprod()
    base_px = float(raw_c.iloc[0])
    tr_close = base_px * tr_factor
    ratio = (tr_close / raw_c.where(raw_c > 0)).fillna(1.0)

    vol = df["volume"].astype(float)
    amt = df["amount"].astype(float)
    amt = amt.where(amt > 0, vol * raw_c)

    return pd.DataFrame(
        {
            "date": df["date"],
            "symbol": symbol,
            "raw_open": np.round(raw_o, 4),
            "raw_high": np.round(raw_h, 4),
            "raw_low": np.round(raw_l, 4),
            "raw_close": np.round(raw_c, 4),
            "hfq_open": np.round(raw_o * ratio, 4),
            "hfq_high": np.round(raw_h * ratio, 4),
            "hfq_low": np.round(raw_l * ratio, 4),
            "hfq_close": np.round(tr_close, 4),
            "volume": vol,
            "amount": amt,
            "cash_div": cash_s,
            "split_ratio": split_s,
        }
    )


def _fetch_full_stock_history(symbol: str, start_date: str, end_date: str) -> pd.DataFrame | None:
    import akshare as ak

    fetch_fn = getattr(ak, "stock_zh_a_hist_sina", None) or getattr(ak, "stock_zh_a_daily", None)
    if fetch_fn is None:
        raise RuntimeError("AkShare stock daily function unavailable")
    raw = fetch_fn(symbol=symbol)
    hfq = fetch_fn(symbol=symbol, adjust="hfq")
    if raw is None or hfq is None or raw.empty or hfq.empty:
        return None
    raw = raw.copy()
    hfq = hfq.copy()
    raw["date"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    hfq["date"] = pd.to_datetime(hfq["date"]).dt.strftime("%Y-%m-%d")
    merged = pd.merge(
        raw[["date", "open", "high", "low", "close", "volume", "amount"]].rename(
            columns={"open": "raw_open", "high": "raw_high", "low": "raw_low", "close": "raw_close"}
        ),
        hfq[["date", "open", "high", "low", "close"]].rename(
            columns={"open": "hfq_open", "high": "hfq_high", "low": "hfq_low", "close": "hfq_close"}
        ),
        on="date",
        how="inner",
    )
    merged = merged[(merged["date"] >= start_date) & (merged["date"] <= end_date)].copy()
    merged["symbol"] = symbol
    return merged


def validate_panel_integrity(df: pd.DataFrame) -> dict[str, Any]:
    """Verify OHLC bounds, uniqueness, finiteness on valid rows, and monotonic dates.

    When upstream explicit flags (`raw_valid`, `adjustment_valid`) are present
    (as in `20261210.rar` / `qtrade-dev.tar`), missing/quarantined rows are preserved
    as `NaN` while every flagged-valid observation must pass strict OHLC & finiteness checks.
    """
    if df.empty:
        raise ValueError("UPDATER_EMPTY_PANEL")
    if df.duplicated(["date", "symbol"]).any():
        raise ValueError("UPDATER_DUPLICATE_DATE_SYMBOL")

    raw_mask = (
        df["raw_valid"].fillna(False).astype(bool)
        if "raw_valid" in df.columns
        else pd.Series(True, index=df.index)
    )
    adj_mask = (
        df["adjustment_valid"].fillna(False).astype(bool)
        if "adjustment_valid" in df.columns
        else raw_mask
    )

    raw_sub = df.loc[raw_mask]
    if raw_sub.empty:
        raise ValueError("UPDATER_NO_VALID_RAW_ROWS")
    for col in ("raw_open", "raw_high", "raw_low", "raw_close"):
        vals = raw_sub[col].to_numpy(dtype=float)
        if not np.isfinite(vals).all() or (vals <= 0).any():
            raise ValueError(f"UPDATER_NONPOSITIVE_OR_NAN:{col}")

    adj_sub = df.loc[adj_mask]
    for col in ("hfq_open", "hfq_close"):
        vals = adj_sub[col].to_numpy(dtype=float)
        if not np.isfinite(vals).all() or (vals <= 0).any():
            raise ValueError(f"UPDATER_NONPOSITIVE_OR_NAN:{col}")

    bad_ohlc = (raw_sub["raw_low"] > raw_sub[["raw_open", "raw_close"]].min(axis=1) + 1e-3) | (
        raw_sub["raw_high"] < raw_sub[["raw_open", "raw_close"]].max(axis=1) - 1e-3
    )
    if bad_ohlc.any():
        raise ValueError(f"UPDATER_INVALID_OHLC_ROWS:{int(bad_ohlc.sum())}")
    return {
        "rows": int(len(df)),
        "valid_raw_rows": int(raw_mask.sum()),
        "valid_adjusted_rows": int(adj_mask.sum()),
        "symbols": int(df["symbol"].nunique()),
        "start_date": str(df["date"].min()),
        "last_session": str(df["date"].max()),
    }


def update_etf_19_panel_incremental(
    *,
    store: GCSResearchStore,
    panel_name: str = "personal_etf_19_daily",
    bootstrap_start: str = "2017-01-01",
    target_end: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Bootstrap or incrementally update QTrade's 19-ETF universe and sync to GCS."""
    assert_simulation_safety()
    end_date = target_end or effective_closed_date()
    existing_df, _ = store.load_live_panel_if_exists(panel_name)
    etf_symbols = [sym for sym, _, _ in PERSONAL_19_ETF_UNIVERSE]

    if existing_df is None or existing_df.empty:
        frames: list[pd.DataFrame] = []
        for sym in etf_symbols:
            part = _fetch_full_etf_history(sym, bootstrap_start, end_date)
            if part is not None and not part.empty:
                frames.append(part)
        panel = (
            pd.concat(frames, ignore_index=True)
            .sort_values(["date", "symbol"])
            .reset_index(drop=True)
        )
        stats = validate_panel_integrity(panel)
        receipt = store.save_live_panel(
            panel_name,
            panel,
            source_summary={"mode": "bootstrap_full", "appended_rows": len(panel), **stats},
        )
        return panel, receipt

    # Fast incremental path per ETF using Tencent JSON kline + Sina dividend rights check
    updated_parts: list[pd.DataFrame] = []
    appended_total = 0
    reanchored_symbols: list[str] = []

    for sym in etf_symbols:
        sym_hist = existing_df[existing_df["symbol"] == sym].sort_values("date").copy()
        if sym_hist.empty:
            full = _fetch_full_etf_history(sym, bootstrap_start, end_date)
            if full is not None and not full.empty:
                updated_parts.append(full)
                appended_total += len(full)
            continue

        last_d = str(sym_hist["date"].iloc[-1])
        if last_d >= end_date:
            updated_parts.append(sym_hist)
            continue

        rights = fetch_sina_cash_and_split_rights(sym)
        new_actions = [e for e in rights if last_d < e["date"] <= end_date]
        if any(e["split_changed"] for e in new_actions):
            full = _fetch_full_etf_history(sym, bootstrap_start, end_date)
            if full is not None and not full.empty:
                updated_parts.append(full)
                reanchored_symbols.append(sym)
                continue

        qq_new = fetch_tencent_raw_daily(sym, last_d, end_date, max_bars=80)
        qq_after = qq_new[qq_new["date"] > last_d].sort_values("date").copy()
        if qq_after.empty:
            updated_parts.append(sym_hist)
            continue

        cash_map = {e["date"]: float(e["cash_per_unit"]) for e in new_actions}
        last_raw_c = float(sym_hist["raw_close"].iloc[-1])
        last_hfq_c = float(sym_hist["hfq_close"].iloc[-1])
        cur_tr = last_hfq_c
        prev_c = last_raw_c

        hfq_o_list, hfq_h_list, hfq_l_list, hfq_c_list, div_list = [], [], [], [], []
        for row in qq_after.itertuples(index=False):
            c_div = cash_map.get(row.date, 0.0)
            cur_tr = cur_tr * ((float(row.raw_close) + c_div) / prev_c)
            ratio = cur_tr / float(row.raw_close)
            hfq_o_list.append(round(float(row.raw_open) * ratio, 4))
            hfq_h_list.append(round(float(row.raw_high) * ratio, 4))
            hfq_l_list.append(round(float(row.raw_low) * ratio, 4))
            hfq_c_list.append(round(cur_tr, 4))
            div_list.append(c_div)
            prev_c = float(row.raw_close)

        qq_after["hfq_open"] = hfq_o_list
        qq_after["hfq_high"] = hfq_h_list
        qq_after["hfq_low"] = hfq_l_list
        qq_after["hfq_close"] = hfq_c_list
        qq_after["cash_div"] = div_list
        qq_after["split_ratio"] = 1.0
        for extra_c in sym_hist.columns:
            if extra_c not in qq_after.columns:
                qq_after[extra_c] = np.nan
        appended_total += len(qq_after)
        updated_parts.append(pd.concat([sym_hist, qq_after[sym_hist.columns]], ignore_index=True))

    merged = (
        pd.concat(updated_parts, ignore_index=True)
        .drop_duplicates(["date", "symbol"], keep="last")
        .sort_values(["date", "symbol"])
        .reset_index(drop=True)
    )
    stats = validate_panel_integrity(merged)
    receipt = store.save_live_panel(
        panel_name,
        merged,
        source_summary={
            "mode": "incremental_sync",
            "appended_rows": appended_total,
            "reanchored_symbols": reanchored_symbols,
            **stats,
        },
    )
    return merged, receipt


def _populate_extended_stock_columns(
    qq_after: pd.DataFrame,
    sym_hist: pd.DataFrame,
    *,
    factor: float,
    adj_valid: bool,
) -> pd.DataFrame:
    """Populate optional bundle governance columns on newly fetched daily rows."""
    last_row = sym_hist.iloc[-1]
    is_st_prev = bool(last_row["is_st"]) if "is_st" in sym_hist.columns else False
    lim_pct = 0.05 if is_st_prev else 0.10
    prev_closes = [
        float(sym_hist["raw_close"].dropna().iloc[-1])
        if sym_hist["raw_close"].notna().any()
        else float(qq_after["raw_open"].iloc[0]),
        *qq_after["raw_close"].astype(float).tolist()[:-1],
    ]
    pre_arr = np.array(prev_closes, dtype=float)
    defaults: dict[str, Any] = {
        "preclose": np.round(pre_arr, 3),
        "factor": factor if adj_valid else np.nan,
        "limit_up": np.round(pre_arr * (1.0 + lim_pct), 2),
        "limit_down": np.round(pre_arr * (1.0 - lim_pct), 2),
        "raw_valid": True,
        "adjustment_valid": adj_valid,
        "is_st": is_st_prev,
        "suspended": False,
        "score_eligible": bool(adj_valid and not is_st_prev),
        "buy_eligible": bool(not is_st_prev),
        "sell_eligible": True,
        "train_eligible": bool(adj_valid and not is_st_prev),
    }
    for col in sym_hist.columns:
        if col not in qq_after.columns:
            qq_after[col] = defaults.get(col, np.nan)
    return qq_after[list(sym_hist.columns)]


def _fetch_incremental_http_pair(
    sym: str, last_d: str, end_date: str
) -> tuple[str, list[dict[str, Any]], pd.DataFrame, str | None]:
    """Pure-HTTP (no V8) worker for parallel incremental Tencent + Sina rights check."""
    try:
        qq_bars = fetch_tencent_raw_daily(sym, last_d, end_date, max_bars=80)
        rights = fetch_sina_cash_and_split_rights(sym) if not qq_bars.empty else []
        return sym, rights, qq_bars, None
    except Exception as exc:
        return sym, [], pd.DataFrame(), str(exc)


def update_stock_panel_incremental(
    *,
    store: GCSResearchStore,
    symbols: tuple[str, ...],
    panel_name: str = "ashare_mainboard_daily",
    bootstrap_start: str = "2020-06-01",
    target_end: str | None = None,
    seed_df: pd.DataFrame | None = None,
    max_workers: int = 8,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Incrementally update A-share stock RAW + HFQ panel and sync to GCS.

    Uses fast Tencent JSON daily klines (concurrent pure-JSON HTTP) for unchanged-factor
    days and automatically triggers sequential Sina HFQ re-anchoring on the main thread
    only when a stock undergoes a dividend or split.
    """
    assert_simulation_safety()
    end_date = target_end or effective_closed_date()
    existing_df, _ = store.load_live_panel_if_exists(panel_name)
    seeded_from_bundle = False
    if existing_df is None and seed_df is not None:
        existing_df = seed_df.copy()
        seeded_from_bundle = True

    include_defensive = existing_df is None or "sh511010" in set(existing_df["symbol"].unique())
    extra_syms = {"sh510300", "sh511010"} if include_defensive else {"sh510300"}
    all_syms = sorted(set(symbols) | (extra_syms & (set(symbols) | extra_syms)))
    if existing_df is not None and not existing_df.empty and not symbols:
        all_syms = sorted(existing_df["symbol"].astype(str).unique().tolist())

    if existing_df is None or existing_df.empty:
        frames: list[pd.DataFrame] = []
        for sym in all_syms:
            if sym in {"sh510300", "sh511010"}:
                part = _fetch_full_etf_history(sym, bootstrap_start, end_date)
                if part is not None:
                    part = part.drop(columns=["cash_div"], errors="ignore")
            else:
                part = _fetch_full_stock_history(sym, bootstrap_start, end_date)
            if part is not None and not part.empty:
                frames.append(part)
        panel = (
            pd.concat(frames, ignore_index=True)
            .sort_values(["date", "symbol"])
            .reset_index(drop=True)
        )
        stats = validate_panel_integrity(panel)
        receipt = store.save_live_panel(
            panel_name,
            panel,
            source_summary={"mode": "bootstrap_full", "appended_rows": len(panel), **stats},
        )
        return panel, receipt

    by_sym: dict[str, pd.DataFrame] = {
        str(s): grp.sort_values("date").copy()
        for s, grp in existing_df.groupby("symbol", sort=False)
    }

    updated_parts: list[pd.DataFrame] = []
    appended_total = 0
    reanchored: list[str] = []
    stale_targets: list[tuple[str, str]] = []

    for sym in all_syms:
        sym_hist = by_sym.get(sym)
        if sym_hist is None or sym_hist.empty:
            part = (
                _fetch_full_etf_history(sym, bootstrap_start, end_date)
                if sym in {"sh510300", "sh511010"}
                else _fetch_full_stock_history(sym, bootstrap_start, end_date)
            )
            if part is not None and not part.empty:
                part = part.drop(columns=["cash_div"], errors="ignore")
                if existing_df is not None:
                    part = _populate_extended_stock_columns(
                        part, existing_df.iloc[:1], factor=1.0, adj_valid=True
                    )
                updated_parts.append(part)
                appended_total += len(part)
            continue

        last_d = str(sym_hist["date"].iloc[-1])
        if last_d >= end_date:
            updated_parts.append(sym_hist)
        else:
            stale_targets.append((sym, last_d))

    if stale_targets:
        # Fast single-session batch quote path (~2.5s for all 2,759 stocks in ~40 HTTP calls):
        # Activates when updating large universes (>= 50 symbols) and exchange `preclose` confirms
        # `last_d` was the immediate preceding trading day (no intermediate missed sessions).
        remaining_targets: list[tuple[str, str]] = []
        if len(stale_targets) >= 50:
            batch_quotes = fetch_tencent_batch_close_quotes([s for s, _ in stale_targets])
            matched_prev = 0
            checked_prev = 0
            for sym, last_d in stale_targets:
                q = batch_quotes.get(sym)
                if q is None or not (last_d < q["date"] <= end_date):
                    continue
                valid_r = by_sym[sym][by_sym[sym]["raw_close"].notna()]
                if valid_r.empty or str(valid_r["date"].iloc[-1]) != last_d:
                    continue
                prev_c = float(valid_r["raw_close"].iloc[-1])
                if np.isfinite(prev_c) and np.isfinite(q["preclose"]) and q["preclose"] > 0:
                    checked_prev += 1
                    if abs(prev_c - float(q["preclose"])) <= 0.02:
                        matched_prev += 1
            is_single_session_step = checked_prev >= 20 and (matched_prev / checked_prev) >= 0.90
            if is_single_session_step:
                for sym, last_d in stale_targets:
                    sym_hist = by_sym[sym]
                    q = batch_quotes.get(sym)
                    if q is None or not (last_d < q["date"] <= end_date):
                        updated_parts.append(sym_hist)
                        continue
                    if q["suspended"]:
                        susp_row = pd.DataFrame(
                            [
                                {
                                    "date": q["date"],
                                    "symbol": sym,
                                    "raw_open": np.nan,
                                    "raw_high": np.nan,
                                    "raw_low": np.nan,
                                    "raw_close": np.nan,
                                    "hfq_open": np.nan,
                                    "hfq_high": np.nan,
                                    "hfq_low": np.nan,
                                    "hfq_close": np.nan,
                                    "volume": 0.0,
                                    "amount": 0.0,
                                }
                            ]
                        )
                        if "raw_valid" in sym_hist.columns:
                            susp_row["preclose"] = q["preclose"]
                            susp_row["factor"] = np.nan
                            susp_row["limit_up"] = q["limit_up"]
                            susp_row["limit_down"] = q["limit_down"]
                            susp_row["raw_valid"] = False
                            susp_row["adjustment_valid"] = False
                            susp_row["is_st"] = bool(q["is_st"])
                            susp_row["suspended"] = True
                            susp_row["score_eligible"] = False
                            susp_row["buy_eligible"] = False
                            susp_row["sell_eligible"] = False
                            susp_row["train_eligible"] = False
                            susp_row = susp_row[list(sym_hist.columns)]
                        appended_total += 1
                        updated_parts.append(pd.concat([sym_hist, susp_row], ignore_index=True))
                        continue

                    valid_raw_hist = sym_hist[sym_hist["raw_close"].notna()]
                    valid_hfq_hist = sym_hist[sym_hist["hfq_close"].notna()]
                    last_raw_c = (
                        float(valid_raw_hist["raw_close"].iloc[-1])
                        if not valid_raw_hist.empty
                        else np.nan
                    )
                    last_raw_d = (
                        str(valid_raw_hist["date"].iloc[-1])
                        if not valid_raw_hist.empty
                        else ""
                    )
                    last_hfq_c = (
                        float(valid_hfq_hist["hfq_close"].iloc[-1])
                        if not valid_hfq_hist.empty
                        else np.nan
                    )
                    last_hfq_d = (
                        str(valid_hfq_hist["date"].iloc[-1])
                        if not valid_hfq_hist.empty
                        else ""
                    )
                    adj_ok = bool(
                        np.isfinite(last_raw_c)
                        and last_raw_c > 0
                        and np.isfinite(last_hfq_c)
                        and last_hfq_c > 0
                        and last_hfq_d == last_raw_d
                    )
                    prev_factor = (last_hfq_c / last_raw_c) if adj_ok else np.nan
                    pre_q = float(q["preclose"])
                    # Exchange preclose automatically reflects ex-dividend / split adjustments!
                    ex_mult = (
                        (last_raw_c / pre_q)
                        if (
                            adj_ok
                            and last_raw_d == last_d
                            and np.isfinite(pre_q)
                            and pre_q > 0
                            and abs(last_raw_c - pre_q) > 0.015
                        )
                        else 1.0
                    )
                    if abs(ex_mult - 1.0) > 1e-4:
                        reanchored.append(sym)
                    factor = prev_factor * ex_mult if adj_ok else np.nan
                    hc_val = round(q["raw_close"] * factor, 6) if adj_ok else np.nan
                    new_row = pd.DataFrame(
                        [
                            {
                                "date": q["date"],
                                "symbol": sym,
                                "raw_open": q["raw_open"],
                                "raw_high": q["raw_high"],
                                "raw_low": q["raw_low"],
                                "raw_close": q["raw_close"],
                                "hfq_open": round(q["raw_open"] * factor, 6) if adj_ok else np.nan,
                                "hfq_high": round(q["raw_high"] * factor, 6) if adj_ok else np.nan,
                                "hfq_low": round(q["raw_low"] * factor, 6) if adj_ok else np.nan,
                                "hfq_close": hc_val,
                                "volume": q["volume"],
                                "amount": q["amount"],
                            }
                        ]
                    )
                    new_row = _populate_extended_stock_columns(
                        new_row, sym_hist, factor=factor, adj_valid=adj_ok
                    )
                    if "preclose" in new_row.columns and np.isfinite(pre_q):
                        new_row["preclose"] = pre_q
                    if "limit_up" in new_row.columns and np.isfinite(q["limit_up"]):
                        new_row["limit_up"] = q["limit_up"]
                    if "limit_down" in new_row.columns and np.isfinite(q["limit_down"]):
                        new_row["limit_down"] = q["limit_down"]
                    if "is_st" in new_row.columns:
                        new_row["is_st"] = bool(q["is_st"])
                        if q["is_st"]:
                            new_row["score_eligible"] = False
                            new_row["buy_eligible"] = False
                            new_row["train_eligible"] = False
                    appended_total += 1
                    updated_parts.append(pd.concat([sym_hist, new_row], ignore_index=True))
            else:
                remaining_targets = stale_targets
        else:
            remaining_targets = stale_targets
        stale_targets = remaining_targets

    if stale_targets:
        http_results: dict[str, tuple[list[dict[str, Any]], pd.DataFrame]] = {}
        failed_symbols: list[str] = []
        workers = max(1, min(max_workers, len(stale_targets)))
        if workers == 1:
            for sym, last_d in stale_targets:
                _, r_ev, qq_b, err_s = _fetch_incremental_http_pair(sym, last_d, end_date)
                http_results[sym] = (r_ev, qq_b)
                if err_s is not None:
                    failed_symbols.append(sym)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [
                    pool.submit(_fetch_incremental_http_pair, sym, last_d, end_date)
                    for sym, last_d in stale_targets
                ]
                for fut in futs:
                    s_out, r_ev, qq_b, err_s = fut.result()
                    http_results[s_out] = (r_ev, qq_b)
                    if err_s is not None:
                        failed_symbols.append(s_out)

        for sym, last_d in stale_targets:
            sym_hist = by_sym[sym]
            rights, qq_bars = http_results[sym]
            had_corp_action = any(last_d < e["date"] <= end_date for e in rights)
            if had_corp_action and sym not in {"sh510300", "sh511010"}:
                full = _fetch_full_stock_history(sym, str(sym_hist["date"].iloc[0]), end_date)
                if full is not None and not full.empty:
                    full = _populate_extended_stock_columns(
                        full, sym_hist, factor=1.0, adj_valid=True
                    )
                    updated_parts.append(full)
                    reanchored.append(sym)
                    continue

            if qq_bars.empty:
                updated_parts.append(sym_hist)
                continue

            valid_raw_hist = sym_hist[sym_hist["raw_close"].notna()]
            valid_hfq_hist = sym_hist[sym_hist["hfq_close"].notna()]
            last_raw_c = (
                float(valid_raw_hist["raw_close"].iloc[-1]) if not valid_raw_hist.empty else np.nan
            )
            last_raw_d = (
                str(valid_raw_hist["date"].iloc[-1]) if not valid_raw_hist.empty else ""
            )
            last_hfq_c = (
                float(valid_hfq_hist["hfq_close"].iloc[-1]) if not valid_hfq_hist.empty else np.nan
            )
            last_hfq_d = (
                str(valid_hfq_hist["date"].iloc[-1]) if not valid_hfq_hist.empty else ""
            )

            anchor_match = qq_bars[qq_bars["date"] == last_raw_d] if last_raw_d else pd.DataFrame()
            if (
                not anchor_match.empty
                and np.isfinite(last_raw_c)
                and abs(float(anchor_match["raw_close"].iloc[0]) - last_raw_c) > 0.02
                and sym not in {"sh510300", "sh511010"}
            ):
                full = _fetch_full_stock_history(sym, str(sym_hist["date"].iloc[0]), end_date)
                if full is not None and not full.empty:
                    full = _populate_extended_stock_columns(
                        full, sym_hist, factor=1.0, adj_valid=True
                    )
                    updated_parts.append(full)
                    reanchored.append(sym)
                    continue

            qq_after = qq_bars[qq_bars["date"] > last_d].sort_values("date").copy()
            if qq_after.empty:
                updated_parts.append(sym_hist)
                continue

            adj_ok = bool(
                np.isfinite(last_raw_c)
                and last_raw_c > 0
                and np.isfinite(last_hfq_c)
                and last_hfq_c > 0
                and last_hfq_d == last_raw_d
            )
            factor = (last_hfq_c / last_raw_c) if adj_ok else np.nan
            qq_after["hfq_open"] = (
                np.round(qq_after["raw_open"] * factor, 6) if adj_ok else np.nan
            )
            qq_after["hfq_high"] = (
                np.round(qq_after["raw_high"] * factor, 6) if adj_ok else np.nan
            )
            qq_after["hfq_low"] = (
                np.round(qq_after["raw_low"] * factor, 6) if adj_ok else np.nan
            )
            qq_after["hfq_close"] = (
                np.round(qq_after["raw_close"] * factor, 6) if adj_ok else np.nan
            )
            qq_after = _populate_extended_stock_columns(
                qq_after, sym_hist, factor=factor, adj_valid=adj_ok
            )
            appended_total += len(qq_after)
            updated_parts.append(pd.concat([sym_hist, qq_after], ignore_index=True))

    merged = (
        pd.concat(updated_parts, ignore_index=True)
        .drop_duplicates(["date", "symbol"], keep="last")
        .sort_values(["date", "symbol"])
        .reset_index(drop=True)
    )
    stats = validate_panel_integrity(merged)
    receipt = store.save_live_panel(
        panel_name,
        merged,
        source_summary={
            "mode": (
                "bundle_seed_and_incremental_sync" if seeded_from_bundle else "incremental_sync"
            ),
            "appended_rows": appended_total,
            "reanchored_symbols": reanchored,
            **stats,
        },
    )
    return merged, receipt


def sync_bundle_mainboard_to_store(
    *,
    bundle_root: Path,
    store: GCSResearchStore,
    panel_name: str = "ashare_bundle_2759_daily",
    start_date: str = "2023-01-01",
    target_end: str | None = None,
    etf_19_df: pd.DataFrame | None = None,
    max_workers: int = 8,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Seed GCSResearchStore from `20261210` `qtrade-data/` (2,759 stocks) & update."""
    from qtrade.research.bundle_loader import load_stitched_bundle_panel

    existing_df, _ = store.load_live_panel_if_exists(panel_name)
    seed_df: pd.DataFrame | None = None
    if existing_df is None or existing_df.empty:
        seed_df, _ = load_stitched_bundle_panel(
            bundle_root,
            start_date=start_date,
            etf_510300_bridge_df=etf_19_df,
        )
        all_syms = tuple(sorted(seed_df["symbol"].astype(str).unique().tolist()))
    else:
        all_syms = tuple(sorted(existing_df["symbol"].astype(str).unique().tolist()))

    return update_stock_panel_incremental(
        store=store,
        symbols=all_syms,
        panel_name=panel_name,
        bootstrap_start=start_date,
        target_end=target_end,
        seed_df=seed_df,
        max_workers=max_workers,
    )
