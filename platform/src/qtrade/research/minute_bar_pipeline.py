"""Streaming minute-bar cleaner, vectorized HF16 intraday factor engine, and execution optimizer.

Tailored to the Baidu Netdisk `A股分钟线+日频量价数据 (2010-2026)` archive structure saved under
`/apps/bypy/qtrade_minute/` (daily `.parquet` entries inside annual `YYYY.zip` archives, as well
as legacy CSV/Feather archives), streaming directly in Google Colab RAM -> ZSTD Parquet on Google
Drive / GCS without unpacking multi-gigabyte raw files to disk.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from qtrade.research.strategy_optimization import assert_simulation_safety

HF16_MICROSTRUCTURE_FACTORS: tuple[str, ...] = (
    "hf_rv",
    "hf_downside_rv_ratio",
    "hf_upside_rv_ratio",
    "hf_return_skew",
    "hf_return_kurt",
    "hf_close_vs_vwap",
    "hf_open30m_ret",
    "hf_midday_ret",
    "hf_last30m_ret",
    "hf_smart_money_spread",
    "hf_vol_price_corr",
    "hf_up_vol_share",
    "hf_vol_conc_top10pct",
    "hf_amihud_1m",
    "hf_intraday_max_dd",
    "hf_bar_efficiency",
)

HF2_SMART_MICROSTRUCTURE_FACTORS: tuple[str, ...] = (
    "hf2_bipower_jump",
    "hf2_realized_bipower_vol",
    "hf2_pm_minus_am_ret",
    "hf2_open_to_vwap",
    "hf2_am60_vol_share",
    "hf2_last30_vol_share",
    "hf2_vwap_slope_am_pm",
    "hf2_signed_vol_imb",
)

_IGNORED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".gif",
        ".bmp",
        ".webp",
        ".ico",
        ".url",
        ".lnk",
        ".html",
        ".htm",
        ".pdf",
        ".doc",
        ".docx",
        ".md",
        ".DS_Store",
    }
)

_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "symbol": (
        "code",
        "symbol",
        "ts_code",
        "stock_code",
        "sec_code",
        "instrument",
        "order_book_id",
        "代码",
        "股票代码",
        "证券代码",
    ),
    "datetime": (
        "trade_time",
        "datetime",
        "timestamp",
        "time_key",
        "bar_time",
        "candle_end_time",
        "交易时间",
        "时间",
    ),
    "date": ("date", "trade_date", "trading_date", "day", "日期", "交易日期"),
    "time": ("time", "minute", "hm", "hhmm", "分钟", "时分", "时刻"),
    "open": ("open", "open_price", "开盘", "开盘价"),
    "high": ("high", "high_price", "最高", "最高价"),
    "low": ("low", "low_price", "最低", "最低价"),
    "close": ("close", "close_price", "收盘", "收盘价", "最新价"),
    "volume": ("vol", "volume", "成交量", "成交股数", "手数"),
    "amount": ("amount", "money", "turnover", "成交额", "成交金额"),
}

_SYMBOL_REGEX = re.compile(
    r"(?:(sh|sz|bj)[._-]?(?P<p1>\d{6})|(?P<p2>\d{6})[._-]?(sh|sz|bj|xshg|xshe|xbse))",
    re.IGNORECASE,
)
_BARE_SIX_DIGIT_REGEX = re.compile(r"(?<!\d)(\d{6})(?!\d)")


@dataclass(frozen=True)
class MinuteArchiveCleanReceipt:
    archive_name: str
    frequency: str
    output_parquet_files: list[str]
    hf_factor_parquet: str | None
    total_clean_rows: int
    unique_symbols: int
    first_timestamp: str | None
    last_timestamp: str | None
    skipped_entries: int
    processed_entries: int
    compressed_bytes: int
    manifest_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IntradayExecutionConfig:
    """Causal intraday execution parameters calibrated on 2020-2026 A-share 5m/1m bars.

    Key empirical rules:
    - BUY: Execute immediately at 09:30 Open for normal gaps (`open_gap < max_chase_open_gap`)
      to capture positive morning momentum drift without splitting commission tickets; ONLY
      delay into pullback-VWAP TWAP when `open_gap >= max_chase_open_gap` and the opening bar
      fades (`closes[0] < opens[0]` or 5th bar < 99.5% of open), avoiding bull-trap gap peaks.
    - SELL: Harvest morning liquidity spikes above running VWAP (`sell_spike_vs_vwap_trigger`)
      while disabling tight -1.5% morning noise stops (`sell_breakdown_from_high = -0.075`,
      only guarding genuine limit-down crashes).
    """

    max_chase_open_gap: float = 0.032
    dip_vs_vwap_trigger: float = -0.0020
    buy_slice_end_minute_idx: int = 24
    buy_twap_slices: int = 2
    sell_spike_vs_vwap_trigger: float = 0.0085
    sell_rally_vs_open_trigger: float = 0.0060
    sell_breakdown_from_high: float = -0.075
    sell_deadline_minute_idx: int = 8
    asymmetric_momentum_sell: bool = False
    sell_open_surge_trigger: float = 0.0015
    sell_breakeven_floor: float = 0.0005
    slippage_bps: float = 3.0
    commission_rate: float = 0.00025
    transfer_rate: float = 0.00001
    min_commission_cny: float = 5.0
    sell_stamp_duty_rate: float = 0.0005
    lot_size: int = 100


def canonicalize_cn_symbol(raw: Any, *, allow_index: bool = False) -> str | None:
    """Normalize vendor codes (`000001.SZ`, `600519.XSHG`) to `sz000001` / `sh600519`."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    match = _SYMBOL_REGEX.search(text)
    if match:
        if match.group("p1"):
            prefix = match.group(1).lower()
            digits = match.group("p1")
        else:
            digits = match.group("p2")
            suffix = match.group(4).lower()
            prefix = (
                "sh"
                if suffix in {"sh", "xshg"}
                else ("sz" if suffix in {"sz", "xshe"} else "bj")
            )
        return f"{prefix}{digits}"

    bare = _BARE_SIX_DIGIT_REGEX.search(text)
    if not bare:
        return None
    digits = bare.group(1)
    if digits.startswith(("60", "68", "51", "56", "58")):
        return f"sh{digits}"
    if digits.startswith(("00", "30", "15", "16")):
        return f"sz{digits}"
    if digits.startswith(("43", "83", "87", "92")):
        return f"bj{digits}"
    if allow_index and digits.startswith("399"):
        return f"sz{digits}"
    if allow_index and digits.startswith("000"):
        return f"sh{digits}"
    return None


def _is_ignored_archive_entry(entry_name: str) -> bool:
    base = Path(entry_name).name
    if not base or base.startswith((".", "__", "00.")):
        return True
    if "__MACOSX" in entry_name or "打印" in base or "包邮" in base or "宣传" in base:
        return True
    suffix = Path(base).suffix.lower()
    if suffix in _IGNORED_EXTENSIONS:
        return True
    return suffix not in {".parquet", ".csv", ".txt", ".feather", ".gz"}


def _resolve_columns(columns: list[str]) -> dict[str, str]:
    lower_map = {str(col).strip().lower(): str(col) for col in columns}
    resolved: dict[str, str] = {}
    for canonical, aliases in _COLUMN_ALIASES.items():
        for alias in aliases:
            key = alias.strip().lower()
            if key in lower_map:
                resolved[canonical] = lower_map[key]
                break
    return resolved


def _read_tabular_bytes(raw_bytes: bytes, entry_name: str) -> pd.DataFrame | None:
    suffix = Path(entry_name).suffix.lower()
    if suffix == ".parquet":
        buf = io.BytesIO(raw_bytes)
        schema_names = pq.read_schema(buf).names
        col_map = _resolve_columns(schema_names)
        wanted = list(dict.fromkeys(col_map.values()))
        buf.seek(0)
        return pq.read_table(buf, columns=wanted or None).to_pandas()
    if suffix == ".feather":
        return pd.read_feather(io.BytesIO(raw_bytes))

    compression = "gzip" if suffix == ".gz" else None
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            df = pd.read_csv(
                io.BytesIO(raw_bytes),
                encoding=encoding,
                compression=compression,
                low_memory=False,
            )
            if df.shape[1] >= 4:
                return df
        except Exception:
            continue
    return None


def _format_hhmm(raw_time: pd.Series) -> pd.Series:
    s = raw_time.astype(str).str.strip().str.replace(":", "", regex=False)
    s = s.str.replace(r"\.0$", "", regex=True)
    s = s.apply(lambda v: v.zfill(4)[:4] if len(v) <= 4 else v.zfill(6)[:4])
    return s.str.slice(0, 2) + ":" + s.str.slice(2, 4)


def normalize_minute_dataframe(
    raw_df: pd.DataFrame,
    *,
    fallback_symbol: str | None = None,
    fallback_date: str | None = None,
    allowed_symbols: set[str] | None = None,
    allow_index: bool = False,
) -> pd.DataFrame:
    """Clean and standardize a raw vendor minute-bar DataFrame into canonical QTrade schema.

    Automatically normalizes `vol` from 100-share lots (`手`) to shares (`股`) when `amount / vol`
    is ~100x `close` (as in the Baidu `1m_price` / `5m_price` Parquet dataset).
    """
    empty_cols = [
        "symbol",
        "date",
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
    ]
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=empty_cols)

    col_map = _resolve_columns(list(raw_df.columns))
    for req in ("open", "high", "low", "close"):
        if req not in col_map:
            return pd.DataFrame(columns=empty_cols)

    work = pd.DataFrame(index=raw_df.index)
    if "symbol" in col_map:
        raw_sym = raw_df[col_map["symbol"]]
        unique_map = {
            val: canonicalize_cn_symbol(val, allow_index=allow_index)
            for val in pd.unique(raw_sym)
        }
        work["symbol"] = raw_sym.map(unique_map)
    elif fallback_symbol is not None:
        work["symbol"] = fallback_symbol
    else:
        return pd.DataFrame(columns=empty_cols)

    if allowed_symbols is not None:
        mask_sym = work["symbol"].isin(allowed_symbols)
    else:
        mask_sym = work["symbol"].notna()

    if not bool(mask_sym.any()):
        return pd.DataFrame(columns=empty_cols)

    sub_raw = raw_df.loc[mask_sym].reset_index(drop=True)
    work = work.loc[mask_sym].reset_index(drop=True)

    if "datetime" in col_map:
        raw_dt_s = sub_raw[col_map["datetime"]].astype(str).str.strip()
        if "date" in col_map and bool((raw_dt_s.str.len() <= 8).all()):
            hhmm = _format_hhmm(raw_dt_s)
            raw_d = sub_raw[col_map["date"]].astype(str).str.strip()
            norm_d = raw_d.where(
                raw_d.str.len() != 8,
                raw_d.str.slice(0, 4) + "-" + raw_d.str.slice(4, 6) + "-" + raw_d.str.slice(6, 8),
            )
            ts = pd.to_datetime(norm_d + " " + hhmm, errors="coerce")
        else:
            col_dt = sub_raw[col_map["datetime"]]
            uniq_dt = pd.unique(col_dt)
            if 0 < len(uniq_dt) <= max(1024, len(sub_raw) // 20):
                parsed_uniq = pd.to_datetime(pd.Index(uniq_dt), errors="coerce")
                dt_map = dict(zip(uniq_dt, parsed_uniq, strict=False))
                ts = pd.to_datetime(col_dt.map(dt_map), errors="coerce")
            else:
                ts = pd.to_datetime(col_dt, errors="coerce")
    elif "date" in col_map and "time" in col_map:
        hhmm = _format_hhmm(sub_raw[col_map["time"]])
        raw_d = sub_raw[col_map["date"]].astype(str).str.strip()
        norm_d = raw_d.where(
            raw_d.str.len() != 8,
            raw_d.str.slice(0, 4) + "-" + raw_d.str.slice(4, 6) + "-" + raw_d.str.slice(6, 8),
        )
        ts = pd.to_datetime(norm_d + " " + hhmm, errors="coerce")
    elif fallback_date is not None and "time" in col_map:
        hhmm = _format_hhmm(sub_raw[col_map["time"]])
        ts = pd.to_datetime(f"{fallback_date} " + hhmm, errors="coerce")
    else:
        return pd.DataFrame(columns=empty_cols)

    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)

    work["timestamp"] = ts
    for field in ("open", "high", "low", "close"):
        work[field] = pd.to_numeric(sub_raw[col_map[field]], errors="coerce")

    if "volume" in col_map:
        work["volume"] = pd.to_numeric(sub_raw[col_map["volume"]], errors="coerce").fillna(0.0)
    else:
        work["volume"] = 0.0

    has_amount = "amount" in col_map
    if has_amount:
        work["amount"] = pd.to_numeric(sub_raw[col_map["amount"]], errors="coerce")
    else:
        work["amount"] = np.nan

    valid_ts = work["timestamp"].notna()
    work = work.loc[valid_ts].copy()
    if work.empty:
        return pd.DataFrame(columns=empty_cols)

    minutes_of_day = work["timestamp"].dt.hour * 60 + work["timestamp"].dt.minute
    in_session = ((minutes_of_day >= 570) & (minutes_of_day <= 690)) | (
        (minutes_of_day >= 780) & (minutes_of_day <= 900)
    )
    valid_price = (
        (work["open"] > 0)
        & (work["high"] > 0)
        & (work["low"] > 0)
        & (work["close"] > 0)
        & (work["high"] >= work["low"])
        & (work["volume"] >= 0)
    )
    work = work.loc[in_session & valid_price].copy()
    if work.empty:
        return pd.DataFrame(columns=empty_cols)

    if has_amount:
        pos_mask = (work["volume"] > 0) & (work["amount"] > 0) & (work["close"] > 0)
        if bool(pos_mask.any()):
            sample = work.loc[pos_mask].iloc[:4096]
            ratio = float(np.median(sample["amount"] / (sample["volume"] * sample["close"])))
            if 50.0 < ratio < 150.0:
                # `vol` was recorded in 100-share lots (`手`), convert to shares (`股`)
                work["volume"] = work["volume"] * 100.0
        missing_amt = work["amount"].isna() | (work["amount"] < 0.0)
        work.loc[missing_amt, "amount"] = (
            work.loc[missing_amt, "close"] * work.loc[missing_amt, "volume"]
        )
    else:
        work["amount"] = work["close"] * work["volume"]

    work["date"] = work["timestamp"].dt.strftime("%Y-%m-%d")
    for price_col in ("open", "high", "low", "close"):
        work[price_col] = work[price_col].astype("float32")
    work["volume"] = work["volume"].astype("float64")
    work["amount"] = work["amount"].astype("float64")

    return (
        work[empty_cols]
        .drop_duplicates(subset=["symbol", "timestamp"], keep="last")
        .sort_values(["date", "symbol", "timestamp"])
        .reset_index(drop=True)
    )


def compute_intraday_microstructure_daily_factors(minute_df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized O(N) computation of 16 causal daily microstructure factors from minute bars.

    Uses `np.add.reduceat` / `np.maximum.reduceat` across contiguous `(date, symbol)` segments
    so an entire year of 1-minute A-share bars (~160M rows) aggregates in seconds in Google Colab.
    """
    cols = ["date", "symbol", "bar_count", "intraday_vwap", *HF16_MICROSTRUCTURE_FACTORS]
    if minute_df is None or minute_df.empty:
        return pd.DataFrame(columns=cols)

    df = minute_df.sort_values(["date", "symbol", "timestamp"]).reset_index(drop=True)
    n = len(df)
    ts = pd.to_datetime(df["timestamp"])
    mod = (ts.dt.hour * 60 + ts.dt.minute).to_numpy()
    close = df["close"].astype("float64").to_numpy()
    open_p = df["open"].astype("float64").to_numpy()
    high_p = df["high"].astype("float64").to_numpy()
    low_p = df["low"].astype("float64").to_numpy()
    vol = df["volume"].astype("float64").to_numpy()
    amt = df["amount"].astype("float64").to_numpy()
    sym_arr = df["symbol"].to_numpy()
    date_arr = df["date"].to_numpy()

    is_start = np.empty(n, dtype=bool)
    is_start[0] = True
    if n > 1:
        is_start[1:] = (sym_arr[1:] != sym_arr[:-1]) | (date_arr[1:] != date_arr[:-1])
    starts = np.flatnonzero(is_start)
    ends = np.append(starts[1:], n)
    counts = ends - starts
    g = len(starts)
    group_id = np.repeat(np.arange(g, dtype=np.int64), counts)
    eps = 1e-12

    # Bar-by-bar intraday return (resetting cleanly at each group's opening bar)
    prev_c = np.empty(n, dtype=np.float64)
    prev_c[0] = open_p[0]
    if n > 1:
        prev_c[1:] = close[:-1]
    prev_c[starts] = np.where(open_p[starts] > 0, open_p[starts], close[starts])
    r = close / np.maximum(prev_c, eps) - 1.0

    r2 = r * r
    tot_r2 = np.add.reduceat(r2, starts)
    hf_rv = np.sqrt(tot_r2)
    down_r2 = np.add.reduceat(np.where(r < 0.0, r2, 0.0), starts)
    up_r2 = np.add.reduceat(np.where(r > 0.0, r2, 0.0), starts)
    hf_down_ratio = np.where(tot_r2 > 0.0, down_r2 / (tot_r2 + eps), 0.5)
    hf_up_ratio = np.where(tot_r2 > 0.0, up_r2 / (tot_r2 + eps), 0.5)

    # Skewness & kurtosis per group
    r_mean = np.add.reduceat(r, starts) / np.maximum(counts, 1)
    dr = r - r_mean[group_id]
    var_g = np.add.reduceat(dr * dr, starts) / np.maximum(counts, 1)
    std_g = np.sqrt(np.maximum(var_g, 0.0))
    valid_mom = (counts >= 4) & (std_g > 1e-8)
    safe_std = np.where(valid_mom, std_g, 1.0)[group_id]
    z = dr / safe_std
    m3 = np.add.reduceat(z**3, starts) / np.maximum(counts, 1)
    m4 = np.add.reduceat(z**4, starts) / np.maximum(counts, 1) - 3.0
    hf_skew = np.where(valid_mom, np.clip(m3, -8.0, 8.0), 0.0)
    hf_kurt = np.where(valid_mom, np.clip(m4, -3.0, 25.0), 0.0)

    # True intraday VWAP & Close-vs-VWAP
    tot_vol = np.add.reduceat(vol, starts)
    tot_amt = np.add.reduceat(amt, starts)
    sum_c = np.add.reduceat(close, starts)
    sum_cv = np.add.reduceat(close * vol, starts)
    last_idx = ends - 1
    p_open = np.where(open_p[starts] > 0, open_p[starts], close[starts])
    p_close = close[last_idx]

    raw_vwap = np.where(tot_vol > 0, tot_amt / np.maximum(tot_vol, eps), sum_c / counts)
    # Guard against residual 100x lot mismatch
    ratio_vwap = raw_vwap / np.maximum(p_close, eps)
    vwap = np.where(
        (ratio_vwap > 50.0) & (ratio_vwap < 150.0),
        raw_vwap / 100.0,
        np.where(
            (ratio_vwap < 0.2) | (ratio_vwap > 5.0),
            np.where(tot_vol > 0, sum_cv / np.maximum(tot_vol, eps), sum_c / counts),
            raw_vwap,
        ),
    )
    hf_close_vs_vwap = p_close / np.maximum(vwap, eps) - 1.0

    # Intraday session slices: Open 30m (<= 10:00 = 600), Midday (10:00..14:30 = 870), Last 30m
    idx_arr = np.arange(n, dtype=np.int64)
    last_am_idx = np.maximum.reduceat(np.where(mod <= 600, idx_arr, -1), starts)
    p_1000 = np.where(last_am_idx >= starts, close[np.maximum(last_am_idx, 0)], close[starts])
    last_mid_idx = np.maximum.reduceat(np.where(mod <= 870, idx_arr, -1), starts)
    p_1430 = np.where(last_mid_idx >= starts, close[np.maximum(last_mid_idx, 0)], p_1000)

    hf_open30m_ret = p_1000 / np.maximum(p_open, eps) - 1.0
    hf_midday_ret = p_1430 / np.maximum(p_1000, eps) - 1.0
    hf_last30m_ret = p_close / np.maximum(p_1430, eps) - 1.0

    # Volume-price correlation Corr(close, volume)
    v_mean = tot_vol / np.maximum(counts, 1)
    c_mean = sum_c / np.maximum(counts, 1)
    dc = close - c_mean[group_id]
    dv = vol - v_mean[group_id]
    cov_cv = np.add.reduceat(dc * dv, starts)
    var_c = np.add.reduceat(dc * dc, starts)
    var_v = np.add.reduceat(dv * dv, starts)
    denom_cv = np.sqrt(np.maximum(var_c * var_v, 0.0))
    hf_vp_corr = np.where(
        (counts >= 4) & (denom_cv > 1e-12), cov_cv / np.maximum(denom_cv, eps), 0.0
    )
    hf_vp_corr = np.nan_to_num(np.clip(hf_vp_corr, -1.0, 1.0), nan=0.0)

    # Up-bar volume share & Amihud 1m illiquidity & Bar efficiency
    up_amt = np.add.reduceat(np.where(r > 0.0, amt, 0.0), starts)
    hf_up_vol_share = np.where(tot_amt > 0.0, up_amt / np.maximum(tot_amt, eps), 0.5)
    hf_amihud = np.add.reduceat(np.abs(r) / (amt / 1e8 + 1e-4), starts) / np.maximum(counts, 1)
    abs_dc = np.abs(close - prev_c)
    path_len = np.add.reduceat(abs_dc, starts)
    hf_bar_eff = np.where(path_len > 0.0, np.abs(p_close - p_open) / (path_len + eps), 0.0)

    # Smart money spread, Top-10% volume concentration, and Path-exact Intraday Max Drawdown
    smart_spread = np.zeros(g, dtype=np.float64)
    vol_conc = np.full(g, 0.1, dtype=np.float64)
    intraday_dd = np.zeros(g, dtype=np.float64)
    smart_metric = np.abs(r) / np.sqrt(np.maximum(amt, 1.0))
    bar_hi = np.maximum(high_p, close)
    bar_lo = np.minimum(low_p, close)

    for g_i in range(g):
        s_i = int(starts[g_i])
        e_i = int(ends[g_i])
        cnt = e_i - s_i
        a_seg = amt[s_i:e_i]
        c_seg = close[s_i:e_i]
        v_seg = np.maximum(vol[s_i:e_i], 1.0)
        t_amt = float(tot_amt[g_i])

        # Path-exact intraday max drawdown
        peaks = np.maximum.accumulate(bar_hi[s_i:e_i])
        intraday_dd[g_i] = float(np.max(1.0 - bar_lo[s_i:e_i] / np.maximum(peaks, eps)))

        if t_amt > 0.0:
            top_k = max(1, cnt // 10)
            vol_conc[g_i] = float(np.sum(np.partition(a_seg, -top_k)[-top_k:]) / t_amt)

        order_sm = np.argsort(-smart_metric[s_i:e_i])
        cum_a = np.cumsum(a_seg[order_sm])
        cut = min(cnt, max(1, int(np.searchsorted(cum_a, 0.20 * max(t_amt, 1.0)) + 1)))
        sm_idx = order_sm[:cut]
        sm_vwap = float(np.sum(c_seg[sm_idx] * v_seg[sm_idx]) / np.sum(v_seg[sm_idx]))
        smart_spread[g_i] = sm_vwap / max(float(vwap[g_i]), eps) - 1.0

    out = pd.DataFrame(
        {
            "date": date_arr[starts],
            "symbol": sym_arr[starts],
            "bar_count": counts.astype("int32"),
            "intraday_vwap": np.round(vwap, 6),
            "hf_rv": hf_rv.astype("float32"),
            "hf_downside_rv_ratio": hf_down_ratio.astype("float32"),
            "hf_upside_rv_ratio": hf_up_ratio.astype("float32"),
            "hf_return_skew": hf_skew.astype("float32"),
            "hf_return_kurt": hf_kurt.astype("float32"),
            "hf_close_vs_vwap": hf_close_vs_vwap.astype("float32"),
            "hf_open30m_ret": hf_open30m_ret.astype("float32"),
            "hf_midday_ret": hf_midday_ret.astype("float32"),
            "hf_last30m_ret": hf_last30m_ret.astype("float32"),
            "hf_smart_money_spread": smart_spread.astype("float32"),
            "hf_vol_price_corr": hf_vp_corr.astype("float32"),
            "hf_up_vol_share": hf_up_vol_share.astype("float32"),
            "hf_vol_conc_top10pct": vol_conc.astype("float32"),
            "hf_amihud_1m": hf_amihud.astype("float32"),
            "hf_intraday_max_dd": intraday_dd.astype("float32"),
            "hf_bar_efficiency": hf_bar_eff.astype("float32"),
        },
        columns=cols,
    )
    return out.sort_values(["date", "symbol"]).reset_index(drop=True)


def compute_hf2_smart_daily_factors(minute_df: pd.DataFrame) -> pd.DataFrame:
    """Compute 8 vectorized 2nd-generation institutional 1-minute microstructure factors.

    Zero Python group loops (`O(N)` via `np.add.reduceat`):
    - `hf2_bipower_jump`: Barndorff-Nielsen & Shephard realized jump share `(RV - BV) / RV`
    - `hf2_realized_bipower_vol`: Continuous volatility `sqrt(BV)` uncontaminated by jumps
    - `hf2_pm_minus_am_ret`: Afternoon session return minus morning session return
    - `hf2_open_to_vwap`: Intraday institutional VWAP lift above opening print
    - `hf2_am60_vol_share`: First-60m (`09:30-10:30`) volume share of full day
    - `hf2_last30_vol_share`: Closing-30m (`14:30-15:00`) volume share of full day
    - `hf2_vwap_slope_am_pm`: Afternoon VWAP vs morning VWAP institutional drift
    - `hf2_signed_vol_imb`: Signed 1-minute directional volume imbalance
    """
    cols = ["date", "symbol", *HF2_SMART_MICROSTRUCTURE_FACTORS]
    if minute_df is None or minute_df.empty:
        return pd.DataFrame(columns=cols)

    df = minute_df.sort_values(["date", "symbol", "timestamp"], kind="mergesort").reset_index(
        drop=True
    )
    date_arr = df["date"].to_numpy()
    sym_arr = df["symbol"].to_numpy()
    n = len(df)
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    if n > 1:
        is_new[1:] = (date_arr[1:] != date_arr[:-1]) | (sym_arr[1:] != sym_arr[:-1])
    starts = np.flatnonzero(is_new)
    ends = np.append(starts[1:], n)
    counts = ends - starts
    group_id = np.repeat(np.arange(len(starts), dtype=np.int64), counts)
    within_idx = np.arange(n, dtype=np.int64) - np.repeat(starts, counts)

    open_p = df["open"].astype("float64").to_numpy()
    close = df["close"].astype("float64").to_numpy()
    vol = np.maximum(df["volume"].astype("float64").to_numpy(), 0.0)
    amt = np.maximum(df["amount"].astype("float64").to_numpy(), 0.0)
    eps = 1e-12

    prev_c = np.roll(close, 1)
    prev_c[starts] = np.where(open_p[starts] > 0.0, open_p[starts], close[starts])
    r = np.where((prev_c > 0.0) & (close > 0.0), np.log(close / np.maximum(prev_c, eps)), 0.0)
    r = np.clip(r, -0.25, 0.25)

    abs_r = np.abs(r)
    prev_abs_r = np.roll(abs_r, 1)
    prev_abs_r[starts] = 0.0

    rv = np.add.reduceat(r * r, starts)
    bv = (np.pi / 2.0) * np.add.reduceat(abs_r * prev_abs_r, starts)
    hf2_bipower_jump = np.where(rv > 1e-12, np.maximum(0.0, rv - bv) / (rv + eps), 0.0)
    hf2_bipower_jump = np.clip(hf2_bipower_jump, 0.0, 1.0)
    hf2_realized_bipower_vol = np.sqrt(np.maximum(bv, 0.0))

    tot_vol = np.add.reduceat(vol, starts)
    tot_amt = np.add.reduceat(amt, starts)
    sum_c = np.add.reduceat(close, starts)
    day_vwap = np.where(
        tot_vol > 0.0, tot_amt / np.maximum(tot_vol, eps), sum_c / np.maximum(counts, 1)
    )
    p_open = open_p[starts]
    hf2_open_to_vwap = np.clip(day_vwap / np.maximum(p_open, eps) - 1.0, -0.25, 0.25)

    # Fractional intraday windows (works consistently for both 1m ~240 bars & 5m ~48 bars)
    frac = within_idx / np.maximum(counts[group_id] - 1, 1)
    am_mask = frac <= 0.50
    pm_mask = ~am_mask
    am60_mask = frac <= 0.25
    last30_mask = frac >= 0.875

    p_close = close[ends - 1]
    idx_mid = starts + np.minimum(counts - 1, np.maximum(0, counts // 2))
    p_mid = close[idx_mid]
    am_ret = np.clip(p_mid / np.maximum(p_open, eps) - 1.0, -0.25, 0.25)
    pm_ret = np.clip(p_close / np.maximum(p_mid, eps) - 1.0, -0.25, 0.25)
    hf2_pm_minus_am_ret = np.clip(pm_ret - am_ret, -0.35, 0.35)

    am60_vol = np.add.reduceat(np.where(am60_mask, vol, 0.0), starts)
    last30_vol = np.add.reduceat(np.where(last30_mask, vol, 0.0), starts)
    hf2_am60_vol_share = np.where(tot_vol > 0.0, am60_vol / np.maximum(tot_vol, eps), 0.25)
    hf2_last30_vol_share = np.where(tot_vol > 0.0, last30_vol / np.maximum(tot_vol, eps), 0.125)

    am_amt = np.add.reduceat(np.where(am_mask, amt, 0.0), starts)
    am_vol = np.add.reduceat(np.where(am_mask, vol, 0.0), starts)
    pm_amt = np.add.reduceat(np.where(pm_mask, amt, 0.0), starts)
    pm_vol = np.add.reduceat(np.where(pm_mask, vol, 0.0), starts)
    am_vwap = np.where(am_vol > 0.0, am_amt / np.maximum(am_vol, eps), p_open)
    pm_vwap = np.where(pm_vol > 0.0, pm_amt / np.maximum(pm_vol, eps), p_close)
    hf2_vwap_slope_am_pm = np.clip(pm_vwap / np.maximum(am_vwap, eps) - 1.0, -0.25, 0.25)

    signed_v = np.add.reduceat(vol * np.sign(r), starts)
    hf2_signed_vol_imb = np.where(tot_vol > 0.0, signed_v / np.maximum(tot_vol, eps), 0.0)
    hf2_signed_vol_imb = np.clip(hf2_signed_vol_imb, -1.0, 1.0)

    out = pd.DataFrame(
        {
            "date": date_arr[starts],
            "symbol": sym_arr[starts],
            "hf2_bipower_jump": hf2_bipower_jump.astype("float32"),
            "hf2_realized_bipower_vol": hf2_realized_bipower_vol.astype("float32"),
            "hf2_pm_minus_am_ret": hf2_pm_minus_am_ret.astype("float32"),
            "hf2_open_to_vwap": hf2_open_to_vwap.astype("float32"),
            "hf2_am60_vol_share": hf2_am60_vol_share.astype("float32"),
            "hf2_last30_vol_share": hf2_last30_vol_share.astype("float32"),
            "hf2_vwap_slope_am_pm": hf2_vwap_slope_am_pm.astype("float32"),
            "hf2_signed_vol_imb": hf2_signed_vol_imb.astype("float32"),
        },
        columns=cols,
    )
    return out.sort_values(["date", "symbol"]).reset_index(drop=True)


def clean_baidu_minute_zip_to_parquet(
    zip_path: Path,
    output_dir: Path,
    *,
    frequency: str = "1m",
    allowed_symbols: set[str] | None = None,
    allow_index: bool = False,
    flush_row_threshold: int = 2_000_000,
    compute_hf_factors: bool = True,
    save_raw_minute_bars: bool = True,
) -> MinuteArchiveCleanReceipt:
    """Stream-clean a Baidu Netdisk `.zip` archive directly into ZSTD Parquet + HF16 daily factors.

    Supports both the `4.21更新 / 1m_price_zip / 5m_price_zip` layout (daily `YYYYMMDD.parquet`
    entries inside `YYYY.zip`) and legacy CSV-per-stock / CSV-per-day `.zip` archives.
    """
    assert_simulation_safety()
    zip_path = Path(zip_path)
    output_dir = Path(output_dir)
    bars_dir = output_dir / "bars" / frequency / zip_path.stem
    factors_dir = output_dir / "hf16_daily_factors"
    manifests_dir = output_dir / "manifests"
    if save_raw_minute_bars:
        bars_dir.mkdir(parents=True, exist_ok=True)
    factors_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    buffered_frames: list[pd.DataFrame] = []
    factor_frames: list[pd.DataFrame] = []
    buffered_rows = 0
    total_rows = 0
    skipped_entries = 0
    processed_entries = 0
    part_idx = 0
    written_files: list[Path] = []
    seen_symbols: set[str] = set()
    first_ts: str | None = None
    last_ts: str | None = None

    def _flush_buffer() -> None:
        nonlocal buffered_rows, part_idx, total_rows, first_ts, last_ts
        if not buffered_frames:
            return
        merged = (
            pd.concat(buffered_frames, ignore_index=True)
            .drop_duplicates(subset=["symbol", "timestamp"], keep="last")
            .sort_values(["date", "symbol", "timestamp"])
            .reset_index(drop=True)
        )
        buffered_frames.clear()
        buffered_rows = 0
        if merged.empty:
            return

        total_rows += int(len(merged))
        seen_symbols.update(merged["symbol"].unique().tolist())
        min_t = str(merged["timestamp"].min())
        max_t = str(merged["timestamp"].max())
        if first_ts is None or min_t < first_ts:
            first_ts = min_t
        if last_ts is None or max_t > last_ts:
            last_ts = max_t

        if compute_hf_factors:
            factor_frames.append(compute_intraday_microstructure_daily_factors(merged))

        if save_raw_minute_bars:
            part_path = bars_dir / f"part_{part_idx:04d}.parquet"
            part_idx += 1
            table = pa.Table.from_pandas(merged, preserve_index=False)
            pq.write_table(table, part_path, compression="zstd", compression_level=3)
            written_files.append(part_path)

    date_rx = re.compile(r"(20\d{2}[-_]?\d{2}[-_]?\d{2})")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir() or _is_ignored_archive_entry(info.filename):
                skipped_entries += 1
                continue
            stem = Path(info.filename).stem
            m_date = date_rx.fullmatch(stem) or date_rx.search(stem)
            fb_date: str | None = None
            fb_sym: str | None = None
            if m_date and len(re.sub(r"[-_]", "", m_date.group(1))) == 8:
                digits = re.sub(r"[-_]", "", m_date.group(1))
                fb_date = f"{digits[:4]}-{digits[4:6]}-{digits[6:8]}"
            else:
                fb_sym = canonicalize_cn_symbol(stem, allow_index=allow_index)

            if (
                allowed_symbols is not None
                and fb_sym is not None
                and fb_sym not in allowed_symbols
            ):
                skipped_entries += 1
                continue

            raw_bytes = zf.read(info.filename)
            raw_df = _read_tabular_bytes(raw_bytes, info.filename)
            if raw_df is None:
                skipped_entries += 1
                continue

            clean_df = normalize_minute_dataframe(
                raw_df,
                fallback_symbol=fb_sym,
                fallback_date=fb_date,
                allowed_symbols=allowed_symbols,
                allow_index=allow_index,
            )
            processed_entries += 1
            if clean_df.empty:
                continue

            # If each archive entry is already a full trading day (`YYYYMMDD.parquet`), compute
            # HF16 factors immediately on that day so `(date, symbol)` never splits across flushes!
            if compute_hf_factors and fb_date is not None and clean_df["date"].nunique() == 1:
                factor_frames.append(compute_intraday_microstructure_daily_factors(clean_df))
                if not save_raw_minute_bars:
                    total_rows += int(len(clean_df))
                    seen_symbols.update(clean_df["symbol"].unique().tolist())
                    min_t = str(clean_df["timestamp"].min())
                    max_t = str(clean_df["timestamp"].max())
                    if first_ts is None or min_t < first_ts:
                        first_ts = min_t
                    if last_ts is None or max_t > last_ts:
                        last_ts = max_t
                    continue

            buffered_frames.append(clean_df)
            buffered_rows += int(len(clean_df))
            if buffered_rows >= flush_row_threshold:
                # Only compute HF factors inside _flush_buffer when not already computed per-day
                if fb_date is not None:
                    # Save bars without double-appending factor_frames
                    merged = (
                        pd.concat(buffered_frames, ignore_index=True)
                        .drop_duplicates(subset=["symbol", "timestamp"], keep="last")
                        .sort_values(["date", "symbol", "timestamp"])
                        .reset_index(drop=True)
                    )
                    buffered_frames.clear()
                    buffered_rows = 0
                    total_rows += int(len(merged))
                    seen_symbols.update(merged["symbol"].unique().tolist())
                    min_t = str(merged["timestamp"].min())
                    max_t = str(merged["timestamp"].max())
                    if first_ts is None or min_t < first_ts:
                        first_ts = min_t
                    if last_ts is None or max_t > last_ts:
                        last_ts = max_t
                    if save_raw_minute_bars:
                        part_path = bars_dir / f"part_{part_idx:04d}.parquet"
                        part_idx += 1
                        pq.write_table(
                            pa.Table.from_pandas(merged, preserve_index=False),
                            part_path,
                            compression="zstd",
                            compression_level=3,
                        )
                        written_files.append(part_path)
                else:
                    _flush_buffer()

    if buffered_frames:
        # Check if factor_frames were already computed per-day
        already_factored = len(factor_frames) == processed_entries and len(factor_frames) > 0
        if already_factored:
            merged = (
                pd.concat(buffered_frames, ignore_index=True)
                .drop_duplicates(subset=["symbol", "timestamp"], keep="last")
                .sort_values(["date", "symbol", "timestamp"])
                .reset_index(drop=True)
            )
            buffered_frames.clear()
            buffered_rows = 0
            if not merged.empty:
                total_rows += int(len(merged))
                seen_symbols.update(merged["symbol"].unique().tolist())
                min_t = str(merged["timestamp"].min())
                max_t = str(merged["timestamp"].max())
                if first_ts is None or min_t < first_ts:
                    first_ts = min_t
                if last_ts is None or max_t > last_ts:
                    last_ts = max_t
                if save_raw_minute_bars:
                    part_path = bars_dir / f"part_{part_idx:04d}.parquet"
                    part_idx += 1
                    pq.write_table(
                        pa.Table.from_pandas(merged, preserve_index=False),
                        part_path,
                        compression="zstd",
                        compression_level=3,
                    )
                    written_files.append(part_path)
        else:
            _flush_buffer()

    hf_factor_path_str: str | None = None
    if compute_hf_factors and factor_frames:
        all_factors = (
            pd.concat(factor_frames, ignore_index=True)
            .drop_duplicates(subset=["date", "symbol"], keep="last")
            .sort_values(["date", "symbol"])
            .reset_index(drop=True)
        )
        hf_path = factors_dir / f"hf16_{frequency}_{zip_path.stem}.parquet"
        pq.write_table(
            pa.Table.from_pandas(all_factors, preserve_index=False),
            hf_path,
            compression="zstd",
            compression_level=3,
        )
        hf_factor_path_str = str(hf_path)

    compressed_bytes = sum(p.stat().st_size for p in written_files)
    if hf_factor_path_str is not None and not written_files:
        compressed_bytes = Path(hf_factor_path_str).stat().st_size
    file_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in written_files
    }
    manifest_payload = {
        "schema": "qtrade.minute_archive_clean_manifest.v1",
        "cleaned_at_utc": datetime.now(UTC).isoformat(),
        "archive_name": zip_path.name,
        "frequency": frequency,
        "total_clean_rows": total_rows,
        "unique_symbols": len(seen_symbols),
        "first_timestamp": first_ts,
        "last_timestamp": last_ts,
        "skipped_entries": skipped_entries,
        "processed_entries": processed_entries,
        "compressed_bytes": compressed_bytes,
        "parquet_sha256": file_hashes,
        "hf_factor_parquet": hf_factor_path_str,
    }
    manifest_json = json.dumps(manifest_payload, ensure_ascii=False, sort_keys=True, indent=2)
    manifest_sha = hashlib.sha256(manifest_json.encode("utf-8")).hexdigest()
    (manifests_dir / f"{frequency}_{zip_path.stem}_manifest.json").write_text(
        manifest_json, encoding="utf-8"
    )

    return MinuteArchiveCleanReceipt(
        archive_name=zip_path.name,
        frequency=frequency,
        output_parquet_files=[str(p) for p in written_files],
        hf_factor_parquet=hf_factor_path_str,
        total_clean_rows=total_rows,
        unique_symbols=len(seen_symbols),
        first_timestamp=first_ts,
        last_timestamp=last_ts,
        skipped_entries=skipped_entries,
        processed_entries=processed_entries,
        compressed_bytes=compressed_bytes,
        manifest_sha256=manifest_sha,
    )


def clean_baidu_daily_zip_to_parquet(
    zip_path: Path,
    output_parquet: Path,
    *,
    allowed_symbols: set[str] | None = None,
) -> dict[str, Any]:
    """Consolidate a Baidu `1d_price/YYYY.zip` or `1d_feature/stock_indicator/YYYY.zip` to Parquet.

    Normalizes `code` (`000001.SZ`) -> `symbol` (`sz000001`), `date` (`YYYYMMDD`) -> `YYYY-MM-DD`,
    and preserves official `vwap`, `adj_factor`, `pe_ttm`, `pb`, `turnover_rate_f`, `circ_mv`, etc.
    """
    assert_simulation_safety()
    zip_path = Path(zip_path)
    output_parquet = Path(output_parquet)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir() or _is_ignored_archive_entry(info.filename):
                continue
            if not info.filename.lower().endswith(".parquet"):
                continue
            df = pd.read_parquet(io.BytesIO(zf.read(info.filename)))
            if df.empty or "code" not in df.columns or "date" not in df.columns:
                continue
            uniq_map = {v: canonicalize_cn_symbol(v) for v in pd.unique(df["code"])}
            df["symbol"] = df["code"].map(uniq_map)
            if allowed_symbols is not None:
                df = df.loc[df["symbol"].isin(allowed_symbols)].copy()
            else:
                df = df.loc[df["symbol"].notna()].copy()
            if df.empty:
                continue
            raw_d = df["date"].astype(str).str.strip()
            df["date"] = raw_d.where(
                raw_d.str.len() != 8,
                raw_d.str.slice(0, 4) + "-" + raw_d.str.slice(4, 6) + "-" + raw_d.str.slice(6, 8),
            )
            frames.append(df.drop(columns=["code"]))

    if not frames:
        merged = pd.DataFrame(columns=["date", "symbol"])
    else:
        merged = (
            pd.concat(frames, ignore_index=True)
            .drop_duplicates(subset=["date", "symbol"], keep="last")
            .sort_values(["date", "symbol"])
            .reset_index(drop=True)
        )

    pq.write_table(
        pa.Table.from_pandas(merged, preserve_index=False),
        output_parquet,
        compression="zstd",
        compression_level=3,
    )
    sha = hashlib.sha256(output_parquet.read_bytes()).hexdigest()
    return {
        "archive_name": zip_path.name,
        "output_parquet": str(output_parquet),
        "rows": int(len(merged)),
        "unique_symbols": int(merged["symbol"].nunique()) if not merged.empty else 0,
        "first_date": str(merged["date"].min()) if not merged.empty else None,
        "last_date": str(merged["date"].max()) if not merged.empty else None,
        "columns": list(merged.columns),
        "sha256": sha,
    }


def _calc_cn_trade_fee(
    notional_cny: float,
    side: str,
    cfg: IntradayExecutionConfig,
    *,
    is_etf: bool = False,
) -> float:
    if notional_cny <= 0.0:
        return 0.0
    comm = max(cfg.min_commission_cny, notional_cny * cfg.commission_rate)
    transfer = 0.0 if is_etf else notional_cny * cfg.transfer_rate
    stamp = (
        notional_cny * cfg.sell_stamp_duty_rate
        if (side == "SELL" and not is_etf)
        else 0.0
    )
    return comm + transfer + stamp


def simulate_intraday_execution_vs_open(
    minute_df: pd.DataFrame,
    frozen_orders: list[dict[str, Any]],
    *,
    prior_close_map: dict[str, float] | None = None,
    prior_sellable_qty: dict[str, int] | None = None,
    config: IntradayExecutionConfig | None = None,
) -> dict[str, Any]:
    """Compare naive 09:30 Open execution against causal Intraday Smart-VWAP/TWAP execution.

    Enforces A-share T+1 sellability (`SELL` capped at `prior_sellable_qty`), 100-share lot
    discreteness, and causal bar-by-bar intraday cumulative VWAP (never peeking at full-day VWAP!).
    """
    assert_simulation_safety()
    cfg = config or IntradayExecutionConfig()
    prior_close_map = prior_close_map or {}

    grouped: dict[tuple[str, str], pd.DataFrame] = {}
    if minute_df is not None and not minute_df.empty:
        sorted_m = minute_df.sort_values(["date", "symbol", "timestamp"]).reset_index(drop=True)
        for (day, sym), grp in sorted_m.groupby(["date", "symbol"], sort=False):
            grouped[(str(day), str(sym))] = grp.reset_index(drop=True)

    results: list[dict[str, Any]] = []
    total_saved_cny = 0.0
    total_notional_cny = 0.0

    for order in frozen_orders:
        day = str(order["execution_date"])
        sym = str(order["symbol"])
        side = str(order["side"]).upper()
        req_qty = int(order["quantity"])
        is_etf = sym.startswith(("sh51", "sh56", "sh58", "sz15", "sz16"))

        if side == "SELL" and prior_sellable_qty is not None:
            req_qty = min(req_qty, max(0, int(prior_sellable_qty.get(sym, 0))))
        req_qty = (req_qty // cfg.lot_size) * cfg.lot_size
        if req_qty <= 0:
            continue

        bars = grouped.get((day, sym))
        if bars is None or bars.empty:
            continue

        opens = bars["open"].astype("float64").to_numpy()
        closes = bars["close"].astype("float64").to_numpy()
        highs = bars["high"].astype("float64").to_numpy()
        vols = np.maximum(bars["volume"].astype("float64").to_numpy(), 1.0)
        amts = bars["amount"].astype("float64").to_numpy()
        n_bars = len(bars)

        slip_mult_buy = 1.0 + cfg.slippage_bps / 10_000.0
        slip_mult_sell = 1.0 - cfg.slippage_bps / 10_000.0
        p_open_raw = float(opens[0])
        pre_close = float(prior_close_map.get(sym, p_open_raw))
        open_gap = p_open_raw / max(pre_close, 1e-8) - 1.0

        bar_typ = np.where(amts > 0, amts / vols, closes)
        med_c = float(np.median(closes))
        if med_c > 0 and (50.0 < np.median(bar_typ) / med_c < 150.0):
            bar_typ = bar_typ / 100.0
        elif med_c > 0 and (np.median(bar_typ) / med_c < 0.2 or np.median(bar_typ) / med_c > 5.0):
            bar_typ = closes
        cum_pv = np.cumsum(bar_typ * vols)
        cum_v = np.cumsum(vols)
        running_vwap = cum_pv / np.maximum(cum_v, 1.0)

        if side == "BUY":
            baseline_px = p_open_raw * slip_mult_buy
            baseline_notional = baseline_px * req_qty
            baseline_fee = _calc_cn_trade_fee(baseline_notional, "BUY", cfg, is_etf=is_etf)

            # Check causal bull-trap condition at opening bar close (bar 0 close < open on high gap,
            # or bar 4 close < 0.995 * open when 1m bars are used)
            fade_check_idx = min(n_bars - 1, 4 if n_bars > 60 else 1)
            is_gap_trap = (
                open_gap >= cfg.max_chase_open_gap
                and n_bars >= 3
                and float(closes[fade_check_idx]) < p_open_raw * 0.996
            )

            if not is_gap_trap:
                # Normal gap: execute immediately at 09:30 Open (zero missed upward drift!)
                smart_avg_px = baseline_px
                fill_cost = baseline_notional
                fill_fees = baseline_fee
                filled_qty = req_qty
                reason = "OPEN_MOMENTUM_IMMEDIATE"
            else:
                start_bar = fade_check_idx + 1
                window_end = min(n_bars, max(start_bar + 2, cfg.buy_slice_end_minute_idx))
                reason = "ANTI_GAP_TRAP_DELAYED_TWAP"
                n_slices = max(1, min(cfg.buy_twap_slices, req_qty // cfg.lot_size))
                base_lots = (req_qty // cfg.lot_size) // n_slices
                rem_lots = (req_qty // cfg.lot_size) % n_slices
                slice_qtys = [
                    (base_lots + (1 if s < rem_lots else 0)) * cfg.lot_size
                    for s in range(n_slices)
                ]

                seg_len = max(1, (window_end - start_bar) // n_slices)
                fill_cost = 0.0
                filled_qty = 0
                for s_i, sq in enumerate(slice_qtys):
                    if sq <= 0:
                        continue
                    b_lo = min(n_bars - 1, start_bar + s_i * seg_len)
                    b_hi = min(n_bars, b_lo + seg_len) if s_i < n_slices - 1 else window_end
                    b_hi = max(b_lo + 1, min(n_bars, b_hi))

                    chosen_bar = b_hi - 1
                    for b_idx in range(b_lo, b_hi):
                        dev = float(closes[b_idx] / max(running_vwap[b_idx], 1e-8) - 1.0)
                        if dev <= cfg.dip_vs_vwap_trigger:
                            chosen_bar = b_idx
                            break
                    px = float(closes[chosen_bar]) * slip_mult_buy
                    fill_cost += px * sq
                    filled_qty += sq

                fill_fees = (
                    _calc_cn_trade_fee(fill_cost, "BUY", cfg, is_etf=is_etf) * min(n_slices, 2)
                    if fill_cost < 40_000
                    else _calc_cn_trade_fee(fill_cost, "BUY", cfg, is_etf=is_etf)
                )
                smart_avg_px = fill_cost / max(filled_qty, 1)
            saved_cny = (baseline_notional + baseline_fee) - (fill_cost + fill_fees)
        else:
            baseline_px = p_open_raw * slip_mult_sell
            baseline_notional = baseline_px * req_qty
            baseline_fee = _calc_cn_trade_fee(baseline_notional, "SELL", cfg, is_etf=is_etf)

            # Scale deadline automatically for 1m (~240 bars/day) vs 5m (~48 bars/day)
            scaled_deadline = (
                cfg.sell_deadline_minute_idx * 5
                if n_bars > 60 and cfg.sell_deadline_minute_idx <= 12
                else cfg.sell_deadline_minute_idx
            )
            deadline = min(n_bars - 1, max(1, scaled_deadline))
            chosen_bar = 0
            if cfg.asymmetric_momentum_sell:
                # 100% Causal Asymmetric Sniper Sell:
                # Uses ONLY `open_gap` (known at 09:25 call auction close before 09:30 open):
                # 1) If `open_gap <= sell_open_surge_trigger`: exit immediately at 09:30 Open.
                # 2) ONLY if call auction gaps up strongly (`open_gap > trigger`), trail up to
                #    `deadline` minutes, always filling causally at `closes[chosen_bar]`.
                if open_gap <= cfg.sell_open_surge_trigger:
                    chosen_bar = 0
                    reason = "NO_GAP_SURGE_IMMEDIATE_OPEN"
                    smart_avg_px = p_open_raw * slip_mult_sell
                else:
                    chosen_bar = deadline
                    reason = "GAP_SURGE_TRAIL_DEADLINE"
                    for b_idx in range(0, deadline + 1):
                        dev_vwap = float(closes[b_idx] / max(running_vwap[b_idx], 1e-8) - 1.0)
                        gain_open = float(closes[b_idx] / max(p_open_raw, 1e-8) - 1.0)
                        if (
                            dev_vwap >= cfg.sell_spike_vs_vwap_trigger
                            or gain_open >= cfg.sell_rally_vs_open_trigger
                        ):
                            chosen_bar = b_idx
                            reason = "MORNING_SPIKE_ABOVE_VWAP"
                            break
                        if gain_open <= cfg.sell_breakeven_floor:
                            chosen_bar = b_idx
                            reason = "GAP_SURGE_FLOOR_EXIT"
                            break
                    smart_avg_px = float(closes[chosen_bar]) * slip_mult_sell
            else:
                # Standard v2/v3 mode
                if float(closes[0]) < p_open_raw * 0.997:
                    chosen_bar = 0
                    reason = "WEAK_OPEN_BAR0_EXIT"
                else:
                    chosen_bar = deadline
                    reason = "DEADLINE_VWAP_EXIT"
                    run_hi = float(highs[0])
                    for b_idx in range(1, deadline + 1):
                        run_hi = max(run_hi, float(highs[b_idx]))
                        dev_vwap = float(closes[b_idx] / max(running_vwap[b_idx], 1e-8) - 1.0)
                        gain_open = float(closes[b_idx] / max(p_open_raw, 1e-8) - 1.0)
                        dd_hi = float(closes[b_idx] / max(run_hi, 1e-8) - 1.0)
                        if (
                            dev_vwap >= cfg.sell_spike_vs_vwap_trigger
                            or gain_open >= cfg.sell_rally_vs_open_trigger
                        ):
                            chosen_bar = b_idx
                            reason = "MORNING_SPIKE_ABOVE_VWAP"
                            break
                        if dd_hi <= cfg.sell_breakdown_from_high:
                            chosen_bar = b_idx
                            reason = "INTRADAY_CRASH_GUARD"
                            break
                smart_avg_px = float(closes[chosen_bar]) * slip_mult_sell
            fill_proceeds = smart_avg_px * req_qty
            fill_fees = _calc_cn_trade_fee(fill_proceeds, "SELL", cfg, is_etf=is_etf)
            filled_qty = req_qty
            saved_cny = (fill_proceeds - fill_fees) - (baseline_notional - baseline_fee)

        improvement_bps = (saved_cny / max(baseline_notional, 1e-8)) * 10_000.0
        total_saved_cny += saved_cny
        total_notional_cny += baseline_notional
        results.append(
            {
                "execution_date": day,
                "symbol": sym,
                "side": side,
                "quantity": filled_qty,
                "open_exec_px": round(
                    p_open_raw * (slip_mult_buy if side == "BUY" else slip_mult_sell), 4
                ),
                "smart_intraday_px": round(smart_avg_px, 4),
                "net_improvement_cny": round(saved_cny, 2),
                "net_improvement_bps": round(improvement_bps, 2),
                "execution_reason": reason,
            }
        )

    avg_bps = (total_saved_cny / max(total_notional_cny, 1e-8)) * 10_000.0
    return {
        "order_count": len(results),
        "total_notional_cny": round(total_notional_cny, 2),
        "total_net_improvement_cny": round(total_saved_cny, 2),
        "weighted_improvement_bps": round(avg_bps, 2),
        "orders": results,
    }


def attach_hf_microstructure_to_daily_panel(
    daily_df: pd.DataFrame,
    hf_factors_df: pd.DataFrame,
) -> pd.DataFrame:
    """Left-join pre-aggregated `HF16_MICROSTRUCTURE_FACTORS` onto daily stock/ETF panel."""
    if hf_factors_df is None or hf_factors_df.empty:
        out = daily_df.copy()
        for col in HF16_MICROSTRUCTURE_FACTORS:
            if col not in out.columns:
                out[col] = np.float32(0.0)
        return out

    keep_cols = [
        "date",
        "symbol",
        *[c for c in HF16_MICROSTRUCTURE_FACTORS if c in hf_factors_df.columns],
    ]
    dedup_hf = (
        hf_factors_df[keep_cols]
        .drop_duplicates(subset=["date", "symbol"], keep="last")
        .copy()
    )
    dedup_hf["date"] = pd.to_datetime(dedup_hf["date"]).dt.strftime("%Y-%m-%d")
    out = daily_df.copy()
    orig_date_is_ts = pd.api.types.is_datetime64_any_dtype(out["date"])
    out["_join_date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out = out.merge(
        dedup_hf.rename(columns={"date": "_join_date"}),
        on=["_join_date", "symbol"],
        how="left",
    ).drop(columns=["_join_date"])
    if orig_date_is_ts:
        out["date"] = pd.to_datetime(out["date"])
    return out
