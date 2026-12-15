"""Unified Multi-Source US 1m/5m HF Lake Cleaner + Walk-Forward GBDT Trainer.

Supports FOUR zero-cost / low-cost US high-frequency data sources in one unified schema:
1. Hugging Face `mito0o852/OHLCV-1m` (ZERO key, ZERO cost, 1992..2026-03 monthly 1m Parquet)
2. Kaggle local CSV/Parquet US minute datasets (`--mode ingest-kaggle --kaggle-dir ...`)
3. Alpaca Market Data v2 (`--mode sync-alpaca`, free IEX key for 2016..present live continuation)
4. Yahoo Finance (`run_us_7d_1m_backtest.py` for 7d 1m live microstructure verification)

Strictly enforces `LIVE_TRADING_ENABLED=false` (read-only market data & research training only).
NEVER connects to brokerage trading endpoints and NEVER hardcodes API keys.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from qtrade.research.minute_bar_pipeline import (
    HF2_SMART_MICROSTRUCTURE_FACTORS,
    HF16_MICROSTRUCTURE_FACTORS,
    compute_hf2_smart_daily_factors,
    compute_intraday_microstructure_daily_factors,
)
from qtrade.research.strategy_optimization import assert_simulation_safety

ALPACA_DATA_BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
HF_OHLCV_1M_BASE_URL = "https://huggingface.co/datasets/mito0o852/OHLCV-1m/resolve/main/data"
NY_TZ = ZoneInfo("America/New_York")

# Expanded 100-ticker Nasdaq-100 + S&P-500 High-Liquidity Research Universe + 4 Macro ETFs
US_ALPACA_UNIVERSE_104: tuple[str, ...] = (
    # Macro / Hedge / Safe-Haven ETFs
    "SPY",
    "QQQ",
    "GLD",
    "TLT",
    # Mega-Cap Tech / Semiconductors / AI / Cloud / Software
    "NVDA",
    "AAPL",
    "MSFT",
    "AMZN",
    "META",
    "GOOG",
    "GOOGL",
    "TSLA",
    "AVGO",
    "AMD",
    "NFLX",
    "PLTR",
    "MU",
    "QCOM",
    "ARM",
    "AMAT",
    "LRCX",
    "KLAC",
    "MRVL",
    "INTC",
    "TXN",
    "ADI",
    "NXPI",
    "MCHP",
    "ON",
    "SNPS",
    "CDNS",
    "CRWD",
    "PANW",
    "FTNT",
    "ZS",
    "DDOG",
    "NET",
    "SNOW",
    "ORCL",
    "CRM",
    "NOW",
    "ADBE",
    "INTU",
    "WDAY",
    "TEAM",
    "SHOP",
    "UBER",
    "ABNB",
    "DASH",
    "COIN",
    "APP",
    "ANET",
    "SMCI",
    "DELL",
    "TSM",
    "ASML",
    # Healthcare / Biotech / Consumer / Financials / Industrials (Cross-Sector Breadth!)
    "LLY",
    "UNH",
    "JNJ",
    "ABBV",
    "MRK",
    "TMO",
    "ISRG",
    "VRTX",
    "REGN",
    "GILD",
    "AMGN",
    "COST",
    "WMT",
    "HD",
    "LOW",
    "MCD",
    "SBUX",
    "NKE",
    "PG",
    "KO",
    "PEP",
    "PM",
    "JPM",
    "BAC",
    "GS",
    "MS",
    "BLK",
    "V",
    "MA",
    "AXP",
    "PYPL",
    "BKNG",
    "CAT",
    "DE",
    "GE",
    "HON",
    "RTX",
    "LMT",
    "UNP",
    "ETN",
    "XOM",
    "CVX",
    "COP",
    "SLB",
    "LIN",
    "FCX",
    "NEM",
    "NEE",
    "CEG",
    "VST",
)


def get_alpaca_headers() -> dict[str, str]:
    """Read Alpaca read-only Data API credentials strictly from environment variables."""
    key_id = os.environ.get("APCA_API_KEY_ID", "").strip()
    secret_key = os.environ.get("APCA_API_SECRET_KEY", "").strip()
    if not key_id or not secret_key:
        raise RuntimeError(
            "Missing Alpaca Market Data credentials. Export APCA_API_KEY_ID and "
            "APCA_API_SECRET_KEY in your shell or Colab Secrets (never commit them to code)."
        )
    return {
        "APCA-API-KEY-ID": key_id,
        "APCA-API-SECRET-KEY": secret_key,
        "Accept": "application/json",
    }


def fetch_alpaca_bars_batch(
    symbols: list[str],
    *,
    start_iso: str,
    end_iso: str,
    timeframe: str = "5Min",
    feed: str = "iex",
    adjustment: str = "all",
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch paginated multi-symbol historical bars from Alpaca Market Data v2 (rate-limit safe)."""
    assert_simulation_safety()
    headers = get_alpaca_headers()
    sess = session or requests.Session()
    all_rows: list[dict[str, Any]] = []
    page_token: str | None = None

    while True:
        params: dict[str, Any] = {
            "symbols": ",".join(symbols),
            "timeframe": timeframe,
            "start": start_iso,
            "end": end_iso,
            "limit": 10000,
            "adjustment": adjustment,
            "feed": feed,
            "sort": "asc",
        }
        if page_token:
            params["page_token"] = page_token

        resp = sess.get(ALPACA_DATA_BARS_URL, headers=headers, params=params, timeout=30)
        if resp.status_code == 429:
            time.sleep(2.5)
            continue
        resp.raise_for_status()
        payload = resp.json()
        bars_map = payload.get("bars") or {}
        for sym, blist in bars_map.items():
            for b in blist:
                all_rows.append(
                    {
                        "symbol": sym,
                        "ts_utc": b["t"],
                        "open": float(b["o"]),
                        "high": float(b["h"]),
                        "low": float(b["l"]),
                        "close": float(b["c"]),
                        "volume": float(b["v"]),
                        "vwap": float(b.get("vw", b["c"])),
                        "trade_count": int(b.get("n", 0)),
                    }
                )
        page_token = payload.get("next_page_token")
        if not page_token:
            break
        # Stay comfortably under free tier 200 req/min limit (~0.35s spacing)
        time.sleep(0.35)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    dt_ny = pd.to_datetime(df["ts_utc"], utc=True).dt.tz_convert(NY_TZ)
    df["datetime"] = dt_ny.dt.strftime("%Y-%m-%d %H:%M:%S")
    df["date"] = dt_ny.dt.strftime("%Y-%m-%d")
    df["hhmm"] = dt_ny.dt.strftime("%H%M")
    # Keep regular US exchange hours 09:30-15:59 EST for clean intraday microstructure factors
    df = df[(df["hhmm"] >= "0930") & (df["hhmm"] <= "1559")].copy()
    df["amount"] = df["vwap"] * df["volume"]
    return (
        df[["symbol", "datetime", "date", "open", "high", "low", "close", "volume", "amount"]]
        .sort_values(["symbol", "datetime"])
        .reset_index(drop=True)
    )


def clean_and_normalize_us_minute_df(
    raw_df: pd.DataFrame,
    *,
    allowed_symbols: set[str] | None = None,
) -> pd.DataFrame:
    """Standardize & clean raw Hugging Face / Kaggle / Alpaca US 1m/5m OHLCV bars.

    Cleaning rules:
    - Normalizes column aliases (`ticker`/`symbol`, `timestamp`/`datetime`/`time`).
    - Filters to `allowed_symbols` (when provided) to keep memory small.
    - Converts timestamps to `America/New_York` and keeps regular session `09:30-15:59 EST`.
    - Drops invalid/corrupt ticks (`open/high/low/close <= 0`, `high < low`, `volume < 0`).
    - Deduplicates on `(symbol, datetime)` keeping the last clean bar.
    """
    if raw_df.empty:
        return pd.DataFrame()
    df = raw_df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    rename_map = {}
    if "ticker" in df.columns and "symbol" not in df.columns:
        rename_map["ticker"] = "symbol"
    if "timestamp" in df.columns and "datetime" not in df.columns:
        rename_map["timestamp"] = "datetime"
    elif "time" in df.columns and "datetime" not in df.columns:
        rename_map["time"] = "datetime"
    if rename_map:
        df = df.rename(columns=rename_map)

    req = {"symbol", "datetime", "open", "high", "low", "close", "volume"}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"Raw US minute dataframe missing columns: {sorted(missing)}")

    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    if allowed_symbols is not None:
        df = df[df["symbol"].isin(allowed_symbols)].copy()
        if df.empty:
            return pd.DataFrame()

    dt = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
    df = df[dt.notna()].copy()
    dt_ny = dt.loc[df.index].dt.tz_convert(NY_TZ)
    df["hhmm"] = dt_ny.dt.strftime("%H%M")
    df["date"] = dt_ny.dt.strftime("%Y-%m-%d")
    df["datetime"] = dt_ny.dt.strftime("%Y-%m-%d %H:%M:%S")
    df = df[(df["hhmm"] >= "0930") & (df["hhmm"] <= "1559")].copy()

    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    valid_mask = (
        (df["open"] > 0)
        & (df["high"] > 0)
        & (df["low"] > 0)
        & (df["close"] > 0)
        & (df["high"] >= df["low"])
        & (df["volume"] >= 0)
    )
    df = df[valid_mask].copy()
    if df.empty:
        return pd.DataFrame()

    if "vwap" in df.columns:
        vw = pd.to_numeric(df["vwap"], errors="coerce").fillna(
            (df["high"] + df["low"] + df["close"]) / 3.0
        )
    else:
        vw = (df["high"] + df["low"] + df["close"]) / 3.0
    df["amount"] = vw * df["volume"]
    df = df.drop_duplicates(["symbol", "datetime"], keep="last")
    return (
        df[["symbol", "datetime", "date", "open", "high", "low", "close", "volume", "amount"]]
        .sort_values(["symbol", "datetime"])
        .reset_index(drop=True)
    )


def sync_huggingface_ohlcv_1m_lake(
    output_dir: Path,
    *,
    start_ym: str = "2020-01",
    end_ym: str = "2026-03",
    symbols: tuple[str, ...] = US_ALPACA_UNIVERSE_104,
) -> dict[str, Any]:
    """Stream-clean monthly 1m Parquet files from Hugging Face `mito0o852/OHLCV-1m` (zero key!).

    Streams one monthly Parquet at a time -> filters to `symbols` -> cleans corrupt ticks ->
    computes daily `HF16 + HF2` microstructure factors -> saves compact monthly Parquet ->
    immediately deletes the raw 400MB temporary download so disk usage stays minimal.
    """
    assert_simulation_safety()
    hf_dir = output_dir / "us_hf_daily_1min_huggingface"
    hf_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_dir / "_tmp_hf"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    sy, sm = (int(x) for x in start_ym.split("-"))
    ey, em = (int(x) for x in end_ym.split("-"))
    months: list[str] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        months.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1

    sym_set = set(symbols)
    sess = requests.Session()
    receipt: dict[str, Any] = {"source": "huggingface:mito0o852/OHLCV-1m", "months": {}}

    for ym in months:
        out_p = hf_dir / f"us_hf_daily_{ym}.parquet"
        if out_p.is_file():
            receipt["months"][ym] = {"status": "SKIPPED_CACHED", "path": str(out_p)}
            continue

        url = f"{HF_OHLCV_1M_BASE_URL}/ohlcv_{ym}.parquet"
        raw_p = tmp_dir / f"ohlcv_{ym}.parquet"
        try:
            with sess.get(url, stream=True, timeout=120) as resp:
                if resp.status_code == 404:
                    receipt["months"][ym] = {"status": "NOT_FOUND"}
                    continue
                resp.raise_for_status()
                with raw_p.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)

            raw_df = pd.read_parquet(raw_p, filters=[("ticker", "in", sorted(sym_set))])
            clean_df = clean_and_normalize_us_minute_df(raw_df, allowed_symbols=sym_set)
            if not clean_df.empty:
                hf_daily = extract_us_hf_daily_factors_from_minute_bars(clean_df)
                hf_daily.to_parquet(out_p, index=False)
                receipt["months"][ym] = {
                    "status": "CLEANED",
                    "minute_bars": len(clean_df),
                    "daily_rows": len(hf_daily),
                    "tickers": int(hf_daily["instrument"].nunique()),
                }
                print(
                    f"  [HF {ym}] cleaned {len(clean_df):,} 1m bars -> "
                    f"{len(hf_daily):,} daily HF rows ({hf_daily['instrument'].nunique()} tickers)",
                    flush=True,
                )
            else:
                receipt["months"][ym] = {"status": "EMPTY_AFTER_FILTER"}
        finally:
            if raw_p.is_file():
                raw_p.unlink()

    (output_dir / "sync_receipt_huggingface.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return receipt


def ingest_kaggle_local_dir(
    kaggle_dir: Path,
    output_dir: Path,
    *,
    symbols: tuple[str, ...] = US_ALPACA_UNIVERSE_104,
) -> dict[str, Any]:
    """Clean & standardize locally downloaded Kaggle US minute CSV/Parquet files into HF factors."""
    assert_simulation_safety()
    out_dir = output_dir / "us_hf_daily_kaggle"
    out_dir.mkdir(parents=True, exist_ok=True)
    sym_set = set(symbols)
    files = sorted(list(kaggle_dir.rglob("*.parquet")) + list(kaggle_dir.rglob("*.csv")))
    parts: list[pd.DataFrame] = []
    for fp in files:
        raw = pd.read_parquet(fp) if fp.suffix == ".parquet" else pd.read_csv(fp)
        if "symbol" not in [c.lower() for c in raw.columns] and "ticker" not in [
            c.lower() for c in raw.columns
        ]:
            # Support per-ticker Kaggle CSVs named e.g. `NVDA.csv` or `AAPL_1min.csv`
            inferred = fp.stem.split("_")[0].upper()
            raw["symbol"] = inferred
        clean = clean_and_normalize_us_minute_df(raw, allowed_symbols=sym_set)
        if not clean.empty:
            parts.append(extract_us_hf_daily_factors_from_minute_bars(clean))
    if not parts:
        return {"files_scanned": len(files), "daily_rows": 0}
    merged = (
        pd.concat(parts, ignore_index=True)
        .drop_duplicates(["instrument", "date"], keep="last")
        .sort_values(["instrument", "date"])
        .reset_index(drop=True)
    )
    out_p = out_dir / "us_hf_daily_kaggle_merged.parquet"
    merged.to_parquet(out_p, index=False)
    return {
        "files_scanned": len(files),
        "daily_rows": len(merged),
        "tickers": int(merged["instrument"].nunique()),
        "date_min": str(merged["date"].min()),
        "date_max": str(merged["date"].max()),
        "path": str(out_p),
    }


def extract_us_hf_daily_factors_from_minute_bars(minute_df: pd.DataFrame) -> pd.DataFrame:
    """Compute our A-share-proven HF16 + HF2 microstructure daily factors on US intraday bars."""
    if minute_df.empty:
        return pd.DataFrame()
    # Reuse the exact vectorized factor functions from QTrade's minute_bar_pipeline!
    req_df = minute_df.copy()
    req_df["timestamp"] = pd.to_datetime(req_df["datetime"])
    hf16 = compute_intraday_microstructure_daily_factors(req_df)
    hf2 = compute_hf2_smart_daily_factors(req_df)
    key_col = "symbol" if "symbol" in hf16.columns else "instrument"
    merged = hf16.merge(hf2, on=[key_col, "date"], how="outer")
    if key_col != "instrument":
        merged = merged.rename(columns={key_col: "instrument"})
    # Also compute true daily OHLCV from the same intraday bars
    ohlcv = (
        minute_df.sort_values(["symbol", "datetime"])
        .groupby(["symbol", "date"], as_index=False)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            amount=("amount", "sum"),
        )
        .rename(columns={"symbol": "instrument"})
    )
    out = ohlcv.merge(merged, on=["instrument", "date"], how="left")
    return out.sort_values(["instrument", "date"]).reset_index(drop=True)


def sync_alpaca_yearly_hf_lake(
    output_dir: Path,
    *,
    start_year: int = 2020,
    end_year: int = 2026,
    timeframe: str = "5Min",
    feed: str = "iex",
    symbols: tuple[str, ...] = US_ALPACA_UNIVERSE_104,
) -> dict[str, Any]:
    """Stream-download multi-year US bars by year into resumable per-year HF factor Parquets."""
    assert_simulation_safety()
    hf_dir = output_dir / f"us_hf_daily_{timeframe.lower()}"
    hf_dir.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()
    receipt: dict[str, Any] = {
        "timeframe": timeframe,
        "feed": feed,
        "symbols_requested": len(symbols),
        "years": {},
    }

    for yr in range(start_year, end_year + 1):
        out_p = hf_dir / f"us_hf_daily_{yr}.parquet"
        # Resume cleanly: skip completed past years
        if out_p.is_file() and yr < datetime.now(NY_TZ).year:
            prev_df = pd.read_parquet(out_p)
            receipt["years"][str(yr)] = {
                "status": "SKIPPED_CACHED",
                "rows": len(prev_df),
                "path": str(out_p),
            }
            continue

        year_parts: list[pd.DataFrame] = []
        # Batch 15 symbols per request to stay fast & well inside Alpaca pagination limits
        batch_size = 15
        for i in range(0, len(symbols), batch_size):
            batch = list(symbols[i : i + batch_size])
            mdf = fetch_alpaca_bars_batch(
                batch,
                start_iso=f"{yr}-01-01T00:00:00Z",
                end_iso=f"{yr}-12-31T23:59:59Z",
                timeframe=timeframe,
                feed=feed,
                session=sess,
            )
            if not mdf.empty:
                hf_part = extract_us_hf_daily_factors_from_minute_bars(mdf)
                year_parts.append(hf_part)
            n_batches = (len(symbols) + batch_size - 1) // batch_size
            print(
                f"  [{yr}] synced batch {i // batch_size + 1}/{n_batches} ({len(batch)} symbols)",
                flush=True,
            )

        if year_parts:
            ydf = pd.concat(year_parts, ignore_index=True).drop_duplicates(["instrument", "date"])
            ydf = ydf.sort_values(["instrument", "date"]).reset_index(drop=True)
            ydf.to_parquet(out_p, index=False)
            receipt["years"][str(yr)] = {
                "status": "SYNCED",
                "rows": len(ydf),
                "tickers": int(ydf["instrument"].nunique()),
                "path": str(out_p),
            }
        else:
            receipt["years"][str(yr)] = {"status": "EMPTY", "rows": 0}

    (output_dir / f"sync_receipt_{timeframe.lower()}.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return receipt


def _back_adjust_split_jumps(g: pd.DataFrame) -> pd.DataFrame:
    """Back-adjust overnight corporate-action / cross-source split jumps on OHLC.

    Intraday `HF16 + HF2` microstructure ratios are scale-invariant and untouched;
    this prevents unadjusted splits (e.g. NVDA 10:1, AVGO 10:1, LRCX 10:1, BKNG 25:1)
    from poisoning inter-day momentum features and forward return targets.
    """
    g = g.sort_values("date").copy().reset_index(drop=True)
    if len(g) < 2:
        return g
    o = g["open"].to_numpy(dtype=float)
    c = g["close"].to_numpy(dtype=float)
    factors = np.ones(len(g), dtype=float)
    for i in range(1, len(g)):
        if c[i - 1] > 0 and o[i] > 0:
            ratio = o[i] / c[i - 1]
            # Overnight split or cross-source adjustment discontinuity
            if ratio < 0.55 or ratio > 1.85:
                factors[:i] *= ratio
    for col in ("open", "high", "low", "close"):
        if col in g.columns:
            g[col] = g[col].astype(float) * factors
    return g


def train_walkforward_us_hf_gbdt(
    hf_daily_df: pd.DataFrame,
    *,
    horizon_days: int = 20,
    train_days: int = 252,
    step_days: int = 21,
) -> dict[str, Any]:
    """Strictly purged walk-forward Ridge + LightGBM training on US Daily + HF16 + HF2 factors."""
    assert_simulation_safety()
    from sklearn.linear_model import Ridge

    try:
        import lightgbm as lgb

        has_lgb = True
    except (ImportError, OSError):
        has_lgb = False

    df = hf_daily_df.sort_values(["instrument", "date"]).copy()
    # Add daily momentum/vol features alongside HF16 + HF2 (T-1 & split-adjusted)
    feats_out = []
    for _tk, g in df.groupby("instrument", sort=False):
        g = _back_adjust_split_jumps(g)
        c = g["close"].astype(float)
        r1 = c.pct_change()
        g["ret5"] = c.pct_change(5)
        g["ret20"] = c.pct_change(20)
        g["ret60"] = c.pct_change(60)
        g["vol20"] = r1.rolling(20).std() * np.sqrt(252.0)
        g["sharpe20"] = g["ret20"] / g["vol20"].clip(lower=0.08)
        g["dist_ma50"] = c / c.rolling(50).mean() - 1.0
        # Causal target: buy next open (t+1), exit open (t+1+horizon)
        o_next = g["open"].astype(float).shift(-1)
        g["fwd_ret"] = g["open"].astype(float).shift(-(1 + horizon_days)) / o_next - 1.0
        feats_out.append(g)
    panel = pd.concat(feats_out, ignore_index=True)

    # Filter out macro ETFs from stock alpha training pool
    panel = panel[~panel["instrument"].isin({"SPY", "QQQ", "GLD", "TLT"})].copy()
    hf_cols = [
        c
        for c in list(HF16_MICROSTRUCTURE_FACTORS) + list(HF2_SMART_MICROSTRUCTURE_FACTORS)
        if c in panel.columns
    ]
    base_cols = ["ret5", "ret20", "ret60", "vol20", "sharpe20", "dist_ma50"]
    feat_cols = base_cols + hf_cols

    # Cross-sectional z-score per date (strictly no future leakage)
    z_cols = []
    for c in feat_cols:
        zc = f"z_{c}"
        grp = panel.groupby("date")[c]
        panel[zc] = (
            ((panel[c] - grp.transform("mean")) / (grp.transform("std").fillna(1.0) + 1e-8))
            .clip(-3.5, 3.5)
            .fillna(0.0)
        )
        z_cols.append(zc)

    # Cross-sectionally demeaned target
    g_y = panel.groupby("date")["fwd_ret"]
    panel["y_cs"] = (panel["fwd_ret"] - g_y.transform("mean")).clip(-0.25, 0.25)

    dates = sorted(panel["date"].unique())
    if len(dates) < train_days + step_days + horizon_days + 5:
        raise ValueError(f"Need >= {train_days + step_days + 10} trading days, got {len(dates)}")

    preds_ridge = pd.Series(np.nan, index=panel.index)
    preds_lgb = pd.Series(np.nan, index=panel.index)

    for start_i in range(train_days + horizon_days + 1, len(dates), step_days):
        test_dates = dates[start_i : start_i + step_days]
        # Strict purge gap: exclude the last `horizon_days + 1` days before test_start!
        purge_end = dates[start_i - horizon_days - 2]
        tr_start = dates[max(0, start_i - horizon_days - 1 - train_days)]
        tr = panel[(panel["date"] >= tr_start) & (panel["date"] <= purge_end)].dropna(
            subset=["y_cs"]
        )
        te_mask = panel["date"].isin(test_dates)
        if len(tr) < 500 or not te_mask.any():
            continue

        x_tr = tr[z_cols].to_numpy(dtype=float)
        y_tr = tr["y_cs"].to_numpy(dtype=float)
        x_te = panel.loc[te_mask, z_cols].to_numpy(dtype=float)

        ridge = Ridge(alpha=300.0)
        ridge.fit(x_tr, y_tr)
        preds_ridge.loc[te_mask] = ridge.predict(x_te)

        if has_lgb:
            gbm = lgb.LGBMRegressor(
                n_estimators=180,
                learning_rate=0.03,
                num_leaves=15,
                subsample_for_bin=50000,
                colsample_bytree=0.7,
                subsample=0.8,
                min_child_samples=40,
                reg_lambda=5.0,
                random_state=42,
                verbose=-1,
            )
            gbm.fit(x_tr, y_tr)
            preds_lgb.loc[te_mask] = gbm.predict(x_te)

    panel["pred_ridge"] = preds_ridge
    panel["pred_lgb"] = preds_lgb
    panel["pred_blend"] = (
        0.5 * panel["pred_ridge"].fillna(0) + 0.5 * panel["pred_lgb"].fillna(0)
        if has_lgb
        else panel["pred_ridge"]
    )

    # Compute strict OOS daily Rank/Pearson IC & ICIR
    metrics: dict[str, Any] = {
        "n_features": len(feat_cols),
        "hf_features_included": len(hf_cols),
        "has_lightgbm": has_lgb,
    }
    for col in ("pred_ridge", "pred_lgb", "pred_blend"):
        sub = panel.dropna(subset=[col, "fwd_ret"])
        ics = []
        for _, g in sub.groupby("date"):
            if len(g) >= 20:
                c = np.corrcoef(g[col], g["fwd_ret"])[0, 1]
                if np.isfinite(c):
                    ics.append(float(c))
        if ics:
            arr = np.array(ics)
            metrics[col] = {
                "oos_days": len(arr),
                "mean_ic": round(float(arr.mean()), 4),
                "icir": round(float(arr.mean() / (arr.std(ddof=1) + 1e-9)), 3),
                "pos_ic_pct": round(float((arr > 0).mean() * 100.0), 1),
            }
    return metrics


def main() -> None:
    assert_simulation_safety()
    parser = argparse.ArgumentParser(
        description="Unified Hugging Face + Kaggle + Alpaca US 1m/5m Cleaner & GBDT Trainer"
    )
    parser.add_argument(
        "--mode",
        choices=("sync-hf", "sync-alpaca", "ingest-kaggle", "train", "all"),
        default="train",
    )
    parser.add_argument("--start-ym", type=str, default="2020-01")
    parser.add_argument("--end-ym", type=str, default="2026-03")
    parser.add_argument("--start-year", type=int, default=2020)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--timeframe", type=str, default="5Min")
    parser.add_argument("--feed", choices=("iex", "sip"), default="iex")
    parser.add_argument("--kaggle-dir", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runtime/us_alpaca_hf",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode in ("sync-hf", "all"):
        rec = sync_huggingface_ohlcv_1m_lake(
            args.output_dir, start_ym=args.start_ym, end_ym=args.end_ym
        )
        print(json.dumps(rec, ensure_ascii=False, indent=2), flush=True)

    if args.mode == "sync-alpaca":
        rec = sync_alpaca_yearly_hf_lake(
            args.output_dir,
            start_year=args.start_year,
            end_year=args.end_year,
            timeframe=args.timeframe,
            feed=args.feed,
        )
        print(json.dumps(rec, ensure_ascii=False, indent=2), flush=True)

    if args.mode == "ingest-kaggle":
        if args.kaggle_dir is None or not args.kaggle_dir.exists():
            raise FileNotFoundError("Provide an existing --kaggle-dir containing CSV/Parquet files")
        rec = ingest_kaggle_local_dir(args.kaggle_dir, args.output_dir)
        print(json.dumps(rec, ensure_ascii=False, indent=2), flush=True)

    if args.mode in ("train", "all"):
        # Automatically stitch ALL cleaned sources (Hugging Face + Kaggle + Alpaca) deduplicated!
        files = sorted(args.output_dir.rglob("us_hf_daily_*.parquet"))
        if not files:
            raise FileNotFoundError(f"No cleaned HF Parquet files found under {args.output_dir}")
        full_df = (
            pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
            .drop_duplicates(["instrument", "date"], keep="last")
            .sort_values(["instrument", "date"])
            .reset_index(drop=True)
        )
        metrics = train_walkforward_us_hf_gbdt(full_df)
        out_m = args.output_dir / "us_hf_gbdt_oos_metrics_unified.json"
        out_m.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n=== STRICT PURGED WALK-FORWARD OOS METRICS (UNIFIED US DAILY + HF16 + HF2) ===")
        print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
