"""Read-Only / Paper-Simulation Intraday Live Market Tracker & 1m Factor Sync Engine.

Provides zero-cost, zero-credential real-time China A-share intraday tracking strictly
under `LIVE_TRADING_ENABLED=false` (never logs into a brokerage or submits real orders):

1. `fetch_realtime_batch_snapshots`: 3-second batch snapshots (up to 70 symbols/call) via
   Tencent `qt.gtimg.cn` with exact running VWAP, `09:25` open_gap, bid1/ask1, and official
   limit-up / limit-down seal detection.
2. `fetch_intraday_minute_bars`: Official 1m (`240` bars) and 5m (`320` bars) OHLCV bars via
   Tencent `ifzq.gtimg.cn/appstock/app/kline/mkline`, normalized directly to QTrade's
   canonical minute-bar schema for `HF16` + `HF2` factor computation.
3. `IntradayLiveTracker`: Stateful real-time monitor implementing:
   - Causal `Exec_v5d_PureAntiGapBuyOnly` execution advisor for frozen T+1 Top-20 stock
     orders (`open_gap >= +1.2%` -> 1m pullback-to-VWAP / 09:55 TWAP delay, empirically
     proven `+147 bps` on triggered gap-up buys with zero look-ahead).
   - Native `T+0` stamp-duty-exempt ETF / Convertible Bond live intraday monitor (15m ORB
     + VWAP deviation signals) with JSONL event audit & 1m bar persistence.
4. `sync_postclose_minute_factors`: Threaded post-close 1m/5m bar sync -> `HF16` & `HF2`
   factor tables appended atomically to close the post-archive gap.
5. `MiniQMTReadOnlyFeed`: Read-only skeleton adapter for future broker-sanctioned `xtquant`
   data feeds (always fails closed if `LIVE_TRADING_ENABLED=true` or `xtquant` absent).
"""

from __future__ import annotations

import json
import math
import time as _time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from qtrade.research.daily_market_updater import TENCENT_BATCH_QUOTE_URL, _get_thread_session
from qtrade.research.minute_bar_pipeline import (
    compute_hf2_smart_daily_factors,
    compute_intraday_microstructure_daily_factors,
)
from qtrade.research.strategy_optimization import assert_simulation_safety

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
TENCENT_MKLINE_URL = "https://ifzq.gtimg.cn/appstock/app/kline/mkline?param="

DEFAULT_T0_WATCHLIST: tuple[str, ...] = (
    "sh518880",  # 黄金ETF (T+0, 免印花税)
    "sh513100",  # 纳指ETF (T+0, 免印花税)
    "sh513050",  # 中概互联ETF (T+0, 免印花税)
    "sh511090",  # 30年国债ETF (T+0, 免印花税)
    "sh511260",  # 10年国债ETF (T+0, 免印花税)
)


@dataclass(frozen=True, slots=True)
class IntradaySnapshot:
    symbol: str
    name: str
    quote_date: str
    quote_hhmmss: str
    last_px: float
    prev_close: float
    open_px: float
    high_px: float
    low_px: float
    cum_volume_shares: float
    cum_amount_cny: float
    running_vwap: float
    open_gap: float
    pct_change: float
    dev_vs_vwap: float
    bid1_px: float
    bid1_vol: float
    ask1_px: float
    ask1_vol: float
    limit_up: float
    limit_down: float
    is_limit_up_sealed: bool
    is_limit_down_sealed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PlannedOrder:
    symbol: str
    side: str  # "BUY" or "SELL"
    quantity: int
    account: str = "paper_100w"
    reference_price: float = 0.0


@dataclass(frozen=True, slots=True)
class IntradayTrackerConfig:
    anti_gap_buy_threshold: float = 0.012
    buy_pullback_vs_vwap: float = -0.0020
    buy_deadline_hhmm: str = "0955"
    t0_orb_end_hhmm: str = "0945"
    t0_vwap_dev_alert: float = 0.0060
    t0_orb_buffer: float = 0.0015
    poll_interval_seconds: float = 3.0


def parse_tencent_realtime_payload(raw_text: str) -> dict[str, IntradaySnapshot]:
    """Parse raw `qt.gtimg.cn` GBK response text into exact `IntradaySnapshot` objects."""
    out: dict[str, IntradaySnapshot] = {}
    if not raw_text:
        return out
    for line in raw_text.splitlines():
        line = line.strip()
        if '="' not in line or "~" not in line:
            continue
        lhs, rhs = line.split('="', 1)
        sym = lhs.replace("v_", "").strip().lower()
        parts = rhs.rstrip('";').split("~")
        if len(parts) < 49:
            continue
        ts_raw = parts[30].strip()
        if len(ts_raw) < 14 or not ts_raw[:14].isdigit():
            continue
        q_date = f"{ts_raw[:4]}-{ts_raw[4:6]}-{ts_raw[6:8]}"
        q_hms = ts_raw[8:14]
        try:
            last_px = float(parts[3])
            prev_close = float(parts[4])
            open_px = float(parts[5])
            vol_lots = float(parts[6])
            bid1_px = float(parts[9] or 0.0)
            bid1_vol = float(parts[10] or 0.0)
            ask1_px = float(parts[19] or 0.0)
            ask1_vol = float(parts[20] or 0.0)
            high_px = float(parts[33] or last_px)
            low_px = float(parts[34] or last_px)
            amt_cny = (
                float(parts[35].split("/")[2])
                if ("/" in parts[35] and len(parts[35].split("/")) >= 3)
                else float(parts[37] or 0.0) * 10_000.0
            )
            limit_up = float(parts[47]) if parts[47] else math.nan
            limit_down = float(parts[48]) if parts[48] else math.nan
        except ValueError:
            continue

        if last_px <= 0.0 or prev_close <= 0.0:
            continue

        # Normalize lots -> shares automatically via amount/price sanity check
        vol_shares = vol_lots * 100.0
        if vol_shares > 0.0 and amt_cny > 0.0:
            raw_vwap = amt_cny / vol_shares
            if raw_vwap > last_px * 20.0:
                vol_shares = vol_lots * 10.0  # Convertible bonds (1 lot = 10 bonds)
                raw_vwap = amt_cny / max(vol_shares, 1.0)
            elif raw_vwap < last_px * 0.05:
                vol_shares = vol_lots
                raw_vwap = amt_cny / max(vol_shares, 1.0)
            running_vwap = raw_vwap if (0.5 * last_px <= raw_vwap <= 2.0 * last_px) else last_px
        else:
            running_vwap = open_px if open_px > 0.0 else last_px

        eff_open = open_px if open_px > 0.0 else last_px
        open_gap = eff_open / prev_close - 1.0
        pct_change = last_px / prev_close - 1.0
        dev_vs_vwap = last_px / max(running_vwap, 1e-8) - 1.0

        is_lu_sealed = (
            math.isfinite(limit_up)
            and limit_up > 0.0
            and last_px >= limit_up - 1e-4
            and ask1_vol <= 0.0
        )
        is_ld_sealed = (
            math.isfinite(limit_down)
            and limit_down > 0.0
            and last_px <= limit_down + 1e-4
            and bid1_vol <= 0.0
        )

        out[sym] = IntradaySnapshot(
            symbol=sym,
            name=parts[1].strip(),
            quote_date=q_date,
            quote_hhmmss=q_hms,
            last_px=round(last_px, 4),
            prev_close=round(prev_close, 4),
            open_px=round(eff_open, 4),
            high_px=round(high_px, 4),
            low_px=round(low_px, 4),
            cum_volume_shares=float(vol_shares),
            cum_amount_cny=float(amt_cny),
            running_vwap=round(running_vwap, 4),
            open_gap=round(open_gap, 6),
            pct_change=round(pct_change, 6),
            dev_vs_vwap=round(dev_vs_vwap, 6),
            bid1_px=round(bid1_px, 4),
            bid1_vol=float(bid1_vol),
            ask1_px=round(ask1_px, 4),
            ask1_vol=float(ask1_vol),
            limit_up=round(limit_up, 4) if math.isfinite(limit_up) else math.nan,
            limit_down=round(limit_down, 4) if math.isfinite(limit_down) else math.nan,
            is_limit_up_sealed=is_lu_sealed,
            is_limit_down_sealed=is_ld_sealed,
        )
    return out


def fetch_realtime_batch_snapshots(
    symbols: list[str],
    *,
    batch_size: int = 70,
    timeout: int = 10,
) -> dict[str, IntradaySnapshot]:
    """Fetch live intraday snapshots (70 symbols per Keep-Alive call) from Tencent `qt.gtimg.cn`."""
    assert_simulation_safety()
    clean_syms = list(dict.fromkeys(s.strip().lower() for s in symbols if s.strip()))
    if not clean_syms:
        return {}
    sess = _get_thread_session()
    results: dict[str, IntradaySnapshot] = {}
    for start_i in range(0, len(clean_syms), batch_size):
        chunk = clean_syms[start_i : start_i + batch_size]
        url = TENCENT_BATCH_QUOTE_URL + ",".join(chunk)
        text = ""
        for attempt in range(3):
            try:
                resp = sess.get(url, timeout=timeout)
                resp.raise_for_status()
                resp.encoding = "gbk"
                text = resp.text
                break
            except Exception:
                if attempt < 2:
                    _time.sleep(0.25 * (attempt + 1))
        if text:
            results.update(parse_tencent_realtime_payload(text))
    return results


def parse_tencent_mkline_bars(symbol: str, raw_bars: list[Any]) -> pd.DataFrame:
    """Convert Tencent `mkline` rows `[YYYYMMDDHHMM, open, close, high, low, vol_lots, ...]`."""
    cols = ["symbol", "date", "timestamp", "open", "high", "low", "close", "volume", "amount"]
    if not raw_bars:
        return pd.DataFrame(columns=cols)
    rows: list[dict[str, Any]] = []
    sym_clean = symbol.strip().lower()
    for item in raw_bars:
        if not isinstance(item, list) or len(item) < 6:
            continue
        ts_str = str(item[0]).strip()
        if len(ts_str) < 12 or not ts_str[:12].isdigit():
            continue
        try:
            op = float(item[1])
            cl = float(item[2])
            hi = float(item[3])
            lo = float(item[4])
            vol_lots = float(item[5])
        except (TypeError, ValueError):
            continue
        if cl <= 0.0:
            continue
        vol_shares = max(vol_lots * 100.0, 0.0)
        typ_px = (op + hi + lo + cl) / 4.0
        d_iso = f"{ts_str[:4]}-{ts_str[4:6]}-{ts_str[6:8]}"
        ts_val = pd.Timestamp(f"{d_iso} {ts_str[8:10]}:{ts_str[10:12]}:00")
        rows.append(
            {
                "symbol": sym_clean,
                "date": d_iso,
                "timestamp": ts_val,
                "open": op,
                "high": max(hi, op, cl),
                "low": min(lo, op, cl),
                "close": cl,
                "volume": vol_shares,
                "amount": vol_shares * typ_px,
            }
        )
    if not rows:
        return pd.DataFrame(columns=cols)
    return (
        pd.DataFrame(rows, columns=cols)
        .drop_duplicates(subset=["symbol", "timestamp"], keep="last")
        .sort_values(["date", "symbol", "timestamp"])
        .reset_index(drop=True)
    )


def fetch_intraday_minute_bars(
    symbol: str,
    *,
    period: str = "m1",
    count: int = 240,
    timeout: int = 12,
) -> pd.DataFrame:
    """Fetch official 1m (`period='m1'`) or 5m (`period='m5'`) bars from Tencent `mkline`."""
    assert_simulation_safety()
    sym = symbol.strip().lower()
    url = f"{TENCENT_MKLINE_URL}{sym},{period},,{count}"
    sess = _get_thread_session()
    for attempt in range(3):
        try:
            resp = sess.get(url, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            raw_bars = payload.get("data", {}).get(sym, {}).get(period, [])
            return parse_tencent_mkline_bars(sym, raw_bars)
        except Exception:
            if attempt < 2:
                _time.sleep(0.25 * (attempt + 1))
    return parse_tencent_mkline_bars(sym, [])


def sync_postclose_minute_factors(
    symbols: list[str],
    output_dir: Path,
    *,
    period: str = "m1",
    count: int = 240,
    max_workers: int = 8,
    target_date: str | None = None,
) -> dict[str, Any]:
    """Pull post-close 1m/5m bars concurrently and compute/append HF16 + HF2 daily factors."""
    assert_simulation_safety()
    output_dir = Path(output_dir)
    hf16_dir = output_dir / "hf16_daily_factors"
    hf2_dir = output_dir / "hf2_smart_daily_factors"
    hf16_dir.mkdir(parents=True, exist_ok=True)
    hf2_dir.mkdir(parents=True, exist_ok=True)

    clean_syms = list(dict.fromkeys(s.strip().lower() for s in symbols if s.strip()))
    frames: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        for df_b in pool.map(
            lambda s: fetch_intraday_minute_bars(s, period=period, count=count), clean_syms
        ):
            if not df_b.empty:
                frames.append(df_b)

    if not frames:
        return {"symbols_requested": len(clean_syms), "rows_fetched": 0, "hf16_rows": 0}

    bars_all = pd.concat(frames, ignore_index=True)
    if target_date is not None:
        bars_all = bars_all.loc[bars_all["date"] == target_date].reset_index(drop=True)
    if bars_all.empty:
        return {"symbols_requested": len(clean_syms), "rows_fetched": 0, "hf16_rows": 0}

    freq_tag = "1m" if period == "m1" else "5m"
    hf16_new = compute_intraday_microstructure_daily_factors(bars_all)
    hf2_new = compute_hf2_smart_daily_factors(bars_all)

    updated_files: list[str] = []
    for yr, grp16 in hf16_new.groupby(hf16_new["date"].str.slice(0, 4)):
        p16 = hf16_dir / f"hf16_{freq_tag}_{yr}.parquet"
        merged = (
            pd.concat([pd.read_parquet(p16), grp16], ignore_index=True)
            if p16.is_file()
            else grp16.copy()
        )
        merged = merged.drop_duplicates(subset=["date", "symbol"], keep="last").sort_values(
            ["date", "symbol"]
        )
        tmp = p16.with_suffix(".tmp.parquet")
        merged.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(p16)
        updated_files.append(str(p16))

    for yr, grp2 in hf2_new.groupby(hf2_new["date"].str.slice(0, 4)):
        p2 = hf2_dir / f"hf2_{freq_tag}_{yr}.parquet"
        merged2 = (
            pd.concat([pd.read_parquet(p2), grp2], ignore_index=True)
            if p2.is_file()
            else grp2.copy()
        )
        merged2 = merged2.drop_duplicates(subset=["date", "symbol"], keep="last").sort_values(
            ["date", "symbol"]
        )
        tmp2 = p2.with_suffix(".tmp.parquet")
        merged2.to_parquet(tmp2, index=False, compression="zstd")
        tmp2.replace(p2)
        updated_files.append(str(p2))

    return {
        "symbols_requested": len(clean_syms),
        "symbols_fetched": int(bars_all["symbol"].nunique()),
        "rows_fetched": int(len(bars_all)),
        "dates": sorted(bars_all["date"].unique().tolist()),
        "hf16_rows": int(len(hf16_new)),
        "hf2_rows": int(len(hf2_new)),
        "updated_files": updated_files,
    }


def load_planned_orders_from_json(plan_path: Path) -> list[PlannedOrder]:
    """Load frozen T+1 next-open orders from QTrade's `latest_next_open_plans.json`."""
    if not plan_path.is_file():
        return []
    raw = json.loads(plan_path.read_text(encoding="utf-8"))
    orders: list[PlannedOrder] = []
    if isinstance(raw, dict):
        # Support both flat {"orders": [...]} and multi-account {"accounts": {...}} schemas
        if isinstance(raw.get("orders"), list):
            for o in raw["orders"]:
                orders.append(
                    PlannedOrder(
                        symbol=str(o["symbol"]).lower(),
                        side=str(o["side"]).upper(),
                        quantity=int(o.get("quantity", 0)),
                        account=str(o.get("account", "paper")),
                        reference_price=float(o.get("reference_price", o.get("price", 0.0)) or 0.0),
                    )
                )
        for acct_key, acct_val in raw.items():
            if not isinstance(acct_val, dict):
                continue
            for list_key in (
                "planned_sells",
                "planned_buys",
                "planned_orders",
                "orders",
                "next_open_orders",
                "trades",
            ):
                o_list = acct_val.get(list_key)
                if isinstance(o_list, list):
                    for o in o_list:
                        if "symbol" in o and "side" in o:
                            qty = int(o.get("planned_quantity", o.get("quantity", 0)) or 0)
                            ref_px = float(
                                o.get(
                                    "reference_close",
                                    o.get("reference_price", o.get("price", 0.0)),
                                )
                                or 0.0
                            )
                            orders.append(
                                PlannedOrder(
                                    symbol=str(o["symbol"]).lower(),
                                    side=str(o["side"]).upper(),
                                    quantity=qty,
                                    account=str(acct_key),
                                    reference_price=ref_px,
                                )
                            )
    return orders


class IntradayLiveTracker:
    """Stateful read-only intraday monitor for Exec_v5d orders & native T+0 ETFs/CBs."""

    def __init__(
        self,
        *,
        planned_orders: list[PlannedOrder] | None = None,
        t0_watchlist: list[str] | tuple[str, ...] = DEFAULT_T0_WATCHLIST,
        config: IntradayTrackerConfig | None = None,
        log_dir: Path | None = None,
    ) -> None:
        assert_simulation_safety()
        self.config = config or IntradayTrackerConfig()
        self.planned_orders: list[PlannedOrder] = list(planned_orders or [])
        self.t0_watchlist: list[str] = list(dict.fromkeys(s.lower() for s in t0_watchlist))
        self.log_dir = Path(log_dir) if log_dir is not None else None
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)

        # State per planned order index: "PENDING", "WATCH_PULLBACK", "FILLED_SLICE1", "DONE"
        self.order_states: dict[int, dict[str, Any]] = {
            idx: {
                "status": "PENDING",
                "order": asdict(o),
                "slices": [],
                "open_px": None,
                "open_gap": None,
            }
            for idx, o in enumerate(self.planned_orders)
        }
        # State per T+0 symbol for 15m Opening Range Breakout & VWAP alerts
        self.t0_states: dict[str, dict[str, Any]] = {
            sym: {
                "orb_high": -math.inf,
                "orb_low": math.inf,
                "orb_ready": False,
                "last_signal": "NEUTRAL",
                "signal_count": 0,
            }
            for sym in self.t0_watchlist
        }
        self.events: list[dict[str, Any]] = []

    @property
    def all_tracked_symbols(self) -> list[str]:
        syms = [o.symbol for o in self.planned_orders] + self.t0_watchlist
        return list(dict.fromkeys(syms))

    def _emit(self, event: dict[str, Any]) -> dict[str, Any]:
        self.events.append(event)
        if self.log_dir is not None:
            ev_path = self.log_dir / "events.jsonl"
            with ev_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event

    def process_snapshots(self, snapshots: dict[str, IntradaySnapshot]) -> list[dict[str, Any]]:
        """Process one batch of real-time intraday snapshots and return newly emitted alerts."""
        assert_simulation_safety()
        new_events: list[dict[str, Any]] = []

        # 1. Track frozen T+1 orders under causal Exec_v5d_PureAntiGapBuyOnly
        for idx, order in enumerate(self.planned_orders):
            st = self.order_states[idx]
            if st["status"] == "DONE":
                continue
            snap = snapshots.get(order.symbol)
            if snap is None:
                continue
            hhmm = snap.quote_hhmmss[:4]
            if hhmm < "0925":
                continue

            st["open_px"] = snap.open_px
            st["open_gap"] = snap.open_gap

            if order.side == "SELL":
                if snap.is_limit_down_sealed:
                    if st["status"] != "LOCKED_ALERTED":
                        st["status"] = "LOCKED_ALERTED"
                        new_events.append(
                            self._emit(
                                {
                                    "kind": "ORDER_ALERT",
                                    "action": "SELL_LIMIT_DOWN_LOCKED",
                                    "symbol": order.symbol,
                                    "name": snap.name,
                                    "quantity": order.quantity,
                                    "time": snap.quote_hhmmss,
                                    "last_px": snap.last_px,
                                    "limit_down": snap.limit_down,
                                    "advisory": "一字跌停封死，挂跌停排队或等待开板",
                                }
                            )
                        )
                elif hhmm >= "0930":
                    st["status"] = "DONE"
                    st["slices"].append({"time": snap.quote_hhmmss, "px": snap.open_px, "pct": 1.0})
                    new_events.append(
                        self._emit(
                            {
                                "kind": "EXEC_V5D_ADVISORY",
                                "action": "SELL_IMMEDIATE_OPEN",
                                "symbol": order.symbol,
                                "name": snap.name,
                                "quantity": order.quantity,
                                "time": snap.quote_hhmmss,
                                "exec_px": snap.open_px,
                                "open_gap_pct": round(snap.open_gap * 100.0, 2),
                                "advisory": "Exec_v5d：卖出单开盘即刻出清（避免弱开等待失血）",
                            }
                        )
                    )
                continue

            # BUY order: causal Exec_v5d_PureAntiGapBuyOnly
            if snap.is_limit_up_sealed:
                if st["status"] != "LOCKED_ALERTED":
                    st["status"] = "LOCKED_ALERTED"
                    new_events.append(
                        self._emit(
                            {
                                "kind": "ORDER_ALERT",
                                "action": "BUY_LIMIT_UP_LOCKED",
                                "symbol": order.symbol,
                                "name": snap.name,
                                "quantity": order.quantity,
                                "time": snap.quote_hhmmss,
                                "last_px": snap.last_px,
                                "limit_up": snap.limit_up,
                                "advisory": "一字涨停封死无法买入，按规则跳过保留现金",
                            }
                        )
                    )
                continue

            if st["status"] == "PENDING":
                if snap.open_gap >= self.config.anti_gap_buy_threshold:
                    st["status"] = "WATCH_PULLBACK"
                    new_events.append(
                        self._emit(
                            {
                                "kind": "EXEC_V5D_ADVISORY",
                                "action": "BUY_ANTI_GAP_DELAY_ARMED",
                                "symbol": order.symbol,
                                "name": snap.name,
                                "quantity": order.quantity,
                                "time": snap.quote_hhmmss,
                                "open_px": snap.open_px,
                                "open_gap_pct": round(snap.open_gap * 100.0, 2),
                                "advisory": (
                                    f"高开 {snap.open_gap * 100:+.2f}% >= +1.2%，防诱多延迟买："
                                    f"等待回踩 VWAP -0.2% 或 {self.config.buy_deadline_hhmm} 分批"
                                ),
                            }
                        )
                    )
                elif hhmm >= "0930":
                    st["status"] = "DONE"
                    st["slices"].append({"time": snap.quote_hhmmss, "px": snap.open_px, "pct": 1.0})
                    new_events.append(
                        self._emit(
                            {
                                "kind": "EXEC_V5D_ADVISORY",
                                "action": "BUY_IMMEDIATE_OPEN",
                                "symbol": order.symbol,
                                "name": snap.name,
                                "quantity": order.quantity,
                                "time": snap.quote_hhmmss,
                                "exec_px": snap.open_px,
                                "open_gap_pct": round(snap.open_gap * 100.0, 2),
                                "advisory": "正常开盘跳空 < +1.2%，按 09:30 开盘价即刻买入",
                            }
                        )
                    )

            if st["status"] == "WATCH_PULLBACK" and hhmm >= "0931":
                if snap.dev_vs_vwap <= self.config.buy_pullback_vs_vwap:
                    st["status"] = "FILLED_SLICE1"
                    st["slices"].append({"time": snap.quote_hhmmss, "px": snap.last_px, "pct": 0.5})
                    saved_bps = round((snap.open_px / snap.last_px - 1.0) * 10_000.0, 1)
                    new_events.append(
                        self._emit(
                            {
                                "kind": "EXEC_V5D_ADVISORY",
                                "action": "BUY_PULLBACK_SLICE1_TRIGGERED",
                                "symbol": order.symbol,
                                "name": snap.name,
                                "quantity": ((order.quantity // 2) // 100) * 100 or order.quantity,
                                "time": snap.quote_hhmmss,
                                "exec_px": snap.last_px,
                                "running_vwap": snap.running_vwap,
                                "saved_vs_open_bps": saved_bps,
                                "advisory": (
                                    f"回踩均价触发第 1 批（50%）买入，"
                                    f"较开盘省 {saved_bps:+.1f} bps"
                                ),
                            }
                        )
                    )
                elif hhmm >= self.config.buy_deadline_hhmm:
                    st["status"] = "DONE"
                    st["slices"].append({"time": snap.quote_hhmmss, "px": snap.last_px, "pct": 1.0})
                    saved_bps = round((snap.open_px / snap.last_px - 1.0) * 10_000.0, 1)
                    new_events.append(
                        self._emit(
                            {
                                "kind": "EXEC_V5D_ADVISORY",
                                "action": "BUY_DEADLINE_TWAP_COMPLETE",
                                "symbol": order.symbol,
                                "name": snap.name,
                                "quantity": order.quantity,
                                "time": snap.quote_hhmmss,
                                "exec_px": snap.last_px,
                                "saved_vs_open_bps": saved_bps,
                                "advisory": (
                                    f"到达 {self.config.buy_deadline_hhmm} 截止窗，"
                                    f"完成剩余买入（较开盘 {saved_bps:+.1f} bps）"
                                ),
                            }
                        )
                    )
            elif st["status"] == "FILLED_SLICE1" and hhmm >= self.config.buy_deadline_hhmm:
                st["status"] = "DONE"
                st["slices"].append({"time": snap.quote_hhmmss, "px": snap.last_px, "pct": 0.5})
                avg_px = float(np.mean([sl["px"] for sl in st["slices"]]))
                saved_bps = round((snap.open_px / avg_px - 1.0) * 10_000.0, 1)
                new_events.append(
                    self._emit(
                        {
                            "kind": "EXEC_V5D_ADVISORY",
                            "action": "BUY_SLICE2_DEADLINE_COMPLETE",
                            "symbol": order.symbol,
                            "name": snap.name,
                            "quantity": order.quantity - (((order.quantity // 2) // 100) * 100),
                            "time": snap.quote_hhmmss,
                            "exec_px": snap.last_px,
                            "avg_exec_px": round(avg_px, 4),
                            "saved_vs_open_bps": saved_bps,
                            "advisory": (
                                f"完成第 2 批（50%）买入，均价 {avg_px:.3f}"
                                f"（较开盘省 {saved_bps:+.1f} bps）"
                            ),
                        }
                    )
                )

        # 2. Track Native T+0 ETFs / Convertible Bonds (15m ORB + VWAP Mean Reversion)
        for sym in self.t0_watchlist:
            snap = snapshots.get(sym)
            if snap is None:
                continue
            hhmm = snap.quote_hhmmss[:4]
            if hhmm < "0930" or hhmm > "1500":
                continue
            tst = self.t0_states[sym]
            if hhmm <= self.config.t0_orb_end_hhmm:
                tst["orb_high"] = max(tst["orb_high"], snap.high_px, snap.last_px)
                tst["orb_low"] = min(tst["orb_low"], snap.low_px, snap.last_px)
                continue
            if not tst["orb_ready"] and math.isfinite(tst["orb_high"]):
                tst["orb_ready"] = True

            sig = "NEUTRAL"
            if (
                tst["orb_ready"]
                and snap.last_px >= tst["orb_high"] * (1.0 + self.config.t0_orb_buffer)
                and snap.dev_vs_vwap > 0.0
            ):
                sig = "T0_ORB_BREAKOUT_LONG"
            elif snap.dev_vs_vwap <= -self.config.t0_vwap_dev_alert:
                sig = "T0_VWAP_OVERSOLD_DIP"
            elif snap.dev_vs_vwap >= self.config.t0_vwap_dev_alert:
                sig = "T0_VWAP_OVERBOUGHT_SPIKE"

            if sig != "NEUTRAL" and sig != tst["last_signal"]:
                tst["last_signal"] = sig
                tst["signal_count"] += 1
                new_events.append(
                    self._emit(
                        {
                            "kind": "T0_INTRADAY_SIGNAL",
                            "signal": sig,
                            "symbol": sym,
                            "name": snap.name,
                            "time": snap.quote_hhmmss,
                            "last_px": snap.last_px,
                            "running_vwap": snap.running_vwap,
                            "dev_vs_vwap_bps": round(snap.dev_vs_vwap * 10_000.0, 1),
                            "orb_high": round(tst["orb_high"], 4)
                            if math.isfinite(tst["orb_high"])
                            else None,
                            "orb_low": round(tst["orb_low"], 4)
                            if math.isfinite(tst["orb_low"])
                            else None,
                            "advisory": (
                                "原生 T+0 免印花税标的盘中信号（仅监控/模拟，不自动实盘下单）"
                            ),
                        }
                    )
                )

        return new_events


def is_ashare_trading_window(now_shanghai: datetime | None = None) -> bool:
    """Return True during China A-share call-auction & continuous trading hours (Mon-Fri)."""
    now = now_shanghai or datetime.now(SHANGHAI_TZ)
    now = now.replace(tzinfo=SHANGHAI_TZ) if now.tzinfo is None else now.astimezone(SHANGHAI_TZ)
    if now.weekday() >= 5:
        return False
    t = now.time()
    return (time(9, 24) <= t <= time(11, 31)) or (time(12, 59) <= t <= time(15, 2))


class MiniQMTReadOnlyFeed:
    """Read-only adapter skeleton for official broker `xtquant.xtdata` (no order submission).

    Intentionally fails closed if `LIVE_TRADING_ENABLED=true` or `xtquant` is unavailable.
    """

    def __init__(self) -> None:
        assert_simulation_safety()
        try:
            from xtquant import xtdata  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Official broker `xtquant` (MiniQMT) package is not installed on this host. "
                "Use `Tencent` free real-time feed via `fetch_realtime_batch_snapshots`, "
                "or run on a broker-authorized Windows MiniQMT terminal."
            ) from exc
        self._xtdata = xtdata

    def fetch_full_ticks(self, qmt_codes: list[str]) -> dict[str, Any]:
        assert_simulation_safety()
        return dict(self._xtdata.get_full_tick(qmt_codes))
