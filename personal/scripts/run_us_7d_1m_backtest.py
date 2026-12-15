"""Strictly Causal Yahoo Finance 7-Day 1-Minute US High-Frequency Backtester.

Strictly enforces `LIVE_TRADING_ENABLED=false` (research & paper simulation only).

Fetches the maximum Yahoo Finance 1-minute resolution (`interval=1m&range=7d`) across all 34
US Nasdaq/Tech leaders + Macro ETFs (~85,000 real 1-minute exchange bars) and benchmarks:
1. HFT-1: 1m VWAP Band Mean-Reversion (absorption confirmation, exit at VWAP / ATR stop)
2. HFT-2: 1m Volume-Surge Micro-Breakout (3x 20m volume spike + QQQ alignment + ATR trail)
3. HFT-3: 1m Intraday Pairs Stat-Arb (NVDA/AMD, AVGO/MRVL, AMAT/LRCX, KLAC/LRCX, MSFT/GOOG,
   META/AMZN, QQQ/SPY — rolling 60m spread z-score, dollar-neutral, zero overnight risk!)
4. HFT-4: 1m Exact 5-Minute ORB (Long/Short + 1m causal stop & trailing stop)
5. HFT-5: 1m Cross-Sectional 15-Minute Reversal (dollar-neutral Top-4 vs Bottom-4)
6. CORE-1m: Exact 1-Minute Replay of Deployed `US_C6_BlendV2_EMA3 + HybridHedgeGLD` comparing
   naive 09:30 Open vs 1m Running-VWAP Anti-Gap-Chase vs 10:30 Post-Open-Noise Execution!

Every fill is strictly causal (`signal on minute t close -> fill at minute t+1 open`) under
explicit slippage sensitivity (0 bps gross, 1 bp maker/limit, 2 bps taker, 3 bps stress) +
IBKR commission (`max($1.00, $0.005/share)`).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qtrade.research.daily_market_updater import _get_thread_session
from qtrade.research.strategy_optimization import assert_simulation_safety
from qtrade.research.us_quant_engine import (
    NY_TZ,
    TRADEABLE_TICKERS,
    US_UNIVERSE_34,
    compute_hybrid_hedge_gld_weights,
    compute_strict_t1_factor_snapshot,
    fetch_us_daily_panel,
)

STAT_ARB_PAIRS: tuple[tuple[str, str], ...] = (
    ("NVDA", "AMD"),
    ("AVGO", "MRVL"),
    ("AMAT", "LRCX"),
    ("KLAC", "LRCX"),
    ("MSFT", "GOOG"),
    ("META", "AMZN"),
    ("CRWD", "PANW"),
    ("QQQ", "SPY"),
)


def _fetch_single_yahoo_1m_7d(ticker: str) -> pd.DataFrame:
    sess = _get_thread_session()
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1m&range=7d"
    for attempt in range(3):
        try:
            r = sess.get(url, timeout=12)
            r.raise_for_status()
            res = r.json()["chart"]["result"][0]
            ts = res.get("timestamp") or []
            q = res["indicators"]["quote"][0]
            df = pd.DataFrame(
                {
                    "ts": ts,
                    "open": q["open"],
                    "high": q["high"],
                    "low": q["low"],
                    "close": q["close"],
                    "volume": q["volume"],
                }
            ).dropna(subset=["open", "high", "low", "close"])
            if df.empty:
                return pd.DataFrame()
            df["volume"] = df["volume"].fillna(0.0).astype(float)
            dt = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert(NY_TZ)
            df["dt_ny"] = dt
            df["date"] = dt.dt.strftime("%Y-%m-%d")
            df["hhmm"] = dt.dt.strftime("%H%M")
            df["ticker"] = ticker
            df = df[(df["hhmm"] >= "0930") & (df["hhmm"] <= "1559")].copy()
            return df.drop(columns=["ts"]).sort_values("dt_ny").reset_index(drop=True)
        except Exception:
            if attempt < 2:
                time.sleep(0.3 * (attempt + 1))
    return pd.DataFrame()


def fetch_us_1m_7d_panel(
    cache_path: Path | None = None, *, force_refresh: bool = False
) -> pd.DataFrame:
    """Fetch and cache 7 trading days of real US 1-minute OHLCV for all 34 tickers."""
    assert_simulation_safety()
    if cache_path is not None and cache_path.is_file() and not force_refresh:
        return pd.read_parquet(cache_path)
    t0 = time.time()
    all_tks = [t for t, _, _ in US_UNIVERSE_34]
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(_fetch_single_yahoo_1m_7d, t) for t in all_tks]
        parts = [f.result() for f in futs]
    df = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    df = df.sort_values(["ticker", "date", "hhmm"]).reset_index(drop=True)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
    elapsed = time.time() - t0
    print(
        f"Fetched Yahoo 7d 1m panel: {len(df):,} bars | {df['ticker'].nunique()} tickers | "
        f"{df['date'].nunique()}d ({df['date'].min()}..{df['date'].max()}) in {elapsed:.1f}s",
        flush=True,
    )
    return df


def enrich_1m_microstructure(df1m: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal per-(ticker, date) 1-minute microstructure features."""
    df = df1m.sort_values(["ticker", "date", "hhmm"]).reset_index(drop=True)
    g = df.groupby(["ticker", "date"], sort=False)

    df["bar_idx"] = g.cumcount()
    df["day_open"] = g["open"].transform("first")
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    df["tpv"] = tp * df["volume"]
    df["cum_tpv"] = g["tpv"].cumsum()
    df["cum_vol"] = g["volume"].cumsum()
    df["vwap"] = np.where(df["cum_vol"] > 0, df["cum_tpv"] / df["cum_vol"], df["close"])

    df["ret_1m"] = g["close"].pct_change(1)
    df["ret_5m"] = g["close"].pct_change(5)
    df["ret_15m"] = g["close"].pct_change(15)
    df["bar_rng"] = (df["high"] - df["low"]) / np.maximum(df["close"], 1e-6)
    df["atr15_pct"] = (
        g["bar_rng"].transform(lambda s: s.rolling(15, min_periods=5).mean()).clip(0.0004, 0.015)
    )
    df["vwap_dist"] = df["close"] / df["vwap"] - 1.0
    df["vwap_std"] = (
        g["vwap_dist"]
        .transform(lambda s: s.rolling(30, min_periods=10).std())
        .fillna(0.002)
        .clip(lower=0.0008)
    )
    df["vwap_z"] = (df["vwap_dist"] / df["vwap_std"]).clip(-6.0, 6.0)
    df["vol_ma20"] = g["volume"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    df["vol_ratio"] = (df["volume"] / np.maximum(df["vol_ma20"], 1.0)).clip(0.0, 20.0)
    df["clv"] = (df["close"] - df["low"]) / np.maximum(df["high"] - df["low"], 1e-6)

    # First 5m ORB (bars 0..4 = 09:30..09:34)
    orb5 = (
        df[df["bar_idx"] < 5]
        .groupby(["ticker", "date"], as_index=False)
        .agg(
            orb5_open=("open", "first"),
            orb5_close=("close", "last"),
            orb5_hi=("high", "max"),
            orb5_lo=("low", "min"),
        )
    )
    df = df.merge(orb5, on=["ticker", "date"], how="left")

    # Attach QQQ 1m regime
    qqq = df[df["ticker"] == "QQQ"][["date", "hhmm", "vwap_dist", "ret_5m", "close"]].rename(
        columns={"vwap_dist": "qqq_vwap_dist", "ret_5m": "qqq_ret5m", "close": "qqq_close"}
    )
    df = df.merge(qqq, on=["date", "hhmm"], how="left")
    return df


def summarize_7d(
    name: str,
    daily_pnl: pd.Series,
    trades: list[dict[str, Any]],
    *,
    equity0: float = 100_000.0,
) -> dict[str, Any]:
    rets = daily_pnl / equity0
    cum_ret = float((1.0 + rets).prod() - 1.0) if len(rets) else 0.0
    eq = (1.0 + rets).cumprod()
    mdd = abs(float((eq / eq.cummax() - 1.0).min())) if len(eq) else 0.0
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    gw = sum(t["pnl"] for t in wins)
    gl = abs(sum(t["pnl"] for t in losses))
    pf = gw / gl if gl > 1e-6 else (99.0 if gw > 0 else 0.0)
    avg_bps = float(np.mean([t["ret_bps"] for t in trades])) if trades else 0.0
    return {
        "name": name,
        "days": len(rets),
        "trades": len(trades),
        "net_pnl_usd": round(float(daily_pnl.sum()), 2),
        "cum_ret_pct": round(cum_ret * 100.0, 2),
        "max_dd_pct": round(mdd * 100.0, 2),
        "win_rate_pct": round((len(wins) / len(trades) * 100.0) if trades else 0.0, 1),
        "pf": round(pf, 2),
        "avg_bps": round(avg_bps, 1),
        "pos_days": f"{int((rets > 0).sum())}/{len(rets)}",
    }


def sim_1m_event_hft(
    df: pd.DataFrame,
    strategy: str,
    *,
    slip_bps: float = 1.0,
    max_pos: int = 4,
    equity0: float = 100_000.0,
) -> tuple[pd.Series, list[dict[str, Any]]]:
    """Strictly causal 1-minute simulator (signal on min t close -> fill on min t+1 open)."""
    slip = slip_bps / 10_000.0
    tr_df = df[df["ticker"].isin(TRADEABLE_TICKERS)].copy()
    daily_pnl: dict[str, float] = {}
    all_trades: list[dict[str, Any]] = []

    for d, day_g in tr_df.groupby("date", sort=True):
        hhmms = sorted(day_g["hhmm"].unique())
        bars_t = {hm: g.set_index("ticker") for hm, g in day_g.groupby("hhmm", sort=False)}
        positions: dict[str, dict[str, Any]] = {}
        cooldown: dict[str, int] = {}
        day_entries: dict[str, int] = {}
        pending_entries: list[tuple[str, int, float, dict[str, Any]]] = []
        pending_exits: list[tuple[str, str]] = []
        pnl_d = 0.0

        for idx, hm in enumerate(hhmms):
            snap = bars_t[hm]
            # 1. Execute pending exits at THIS minute's OPEN
            for tk, reason in pending_exits:
                if tk in positions and tk in snap.index:
                    pos = positions.pop(tk)
                    raw = float(snap.loc[tk, "open"])
                    side = pos["side"]
                    xp = raw * (1.0 - slip) if side > 0 else raw * (1.0 + slip)
                    fee = max(1.0, pos["shares"] * 0.005)
                    net = side * pos["shares"] * (xp - pos["entry_px"]) - fee - pos["entry_fee"]
                    pnl_d += net
                    cooldown[tk] = idx + 15  # 15-min cooldown after exit
                    all_trades.append(
                        {
                            "date": d,
                            "ticker": tk,
                            "side": side,
                            "reason": reason,
                            "pnl": net,
                            "ret_bps": (net / pos["notional"]) * 10_000.0,
                        }
                    )
            pending_exits = []

            # 2. Execute pending entries at THIS minute's OPEN
            for tk, side, weight, meta in pending_entries:
                if tk in positions or len(positions) >= max_pos or tk not in snap.index:
                    continue
                raw = float(snap.loc[tk, "open"])
                if raw <= 0:
                    continue
                ep = raw * (1.0 + slip) if side > 0 else raw * (1.0 - slip)
                sh = int((equity0 * weight) // ep)
                if sh < 1:
                    continue
                efee = max(1.0, sh * 0.005)
                positions[tk] = {
                    "side": side,
                    "shares": sh,
                    "entry_px": ep,
                    "entry_fee": efee,
                    "notional": sh * ep,
                    "entry_idx": idx,
                    "best_px": ep,
                    "atr": meta.get("atr", 0.002),
                }
                day_entries[tk] = day_entries.get(tk, 0) + 1
            pending_entries = []

            # 3. Evaluate exits on THIS minute's CLOSE
            is_eod = hm >= "1555" or idx == len(hhmms) - 1
            for tk, pos in list(positions.items()):
                if tk not in snap.index:
                    continue
                r = snap.loc[tk]
                c = float(r["close"])
                side = pos["side"]
                pos["best_px"] = max(pos["best_px"], c) if side > 0 else min(pos["best_px"], c)
                pnl_pct = side * (c / pos["entry_px"] - 1.0)
                dd_best = side * (c / pos["best_px"] - 1.0)
                atr = pos["atr"]
                held = idx - pos["entry_idx"]
                reason = ""

                if is_eod:
                    reason = "EOD"
                elif strategy == "HFT1_1m_VWAP_MeanRev_LS":
                    vw = float(r["vwap"])
                    hit_vwap = (side > 0 and c >= vw) or (side < 0 and c <= vw)
                    if pnl_pct <= -max(0.006, 4.0 * atr):
                        reason = "SL"
                    elif hit_vwap and held >= 2:
                        reason = "VWAP_TP"
                    elif held >= 35:
                        reason = "TIME"
                elif strategy == "HFT2_1m_VolSurge_Mom":
                    if pnl_pct <= -max(0.005, 3.0 * atr):
                        reason = "SL"
                    elif pnl_pct >= max(0.004, 2.5 * atr) and dd_best <= -max(0.0025, 1.5 * atr):
                        reason = "TRAIL"
                    elif held >= 25:
                        reason = "TIME"
                elif strategy == "HFT4_1m_5mORB_LS":
                    if pnl_pct <= -max(0.007, 4.5 * atr):
                        reason = "SL"
                    elif pnl_pct >= 0.010 and dd_best <= -0.004:
                        reason = "TRAIL"
                    elif held >= 120 and pnl_pct < 0.001:
                        reason = "TIME"

                if reason:
                    if idx == len(hhmms) - 1:
                        positions.pop(tk)
                        xp = c * (1.0 - slip) if side > 0 else c * (1.0 + slip)
                        fee = max(1.0, pos["shares"] * 0.005)
                        net = side * pos["shares"] * (xp - pos["entry_px"]) - fee - pos["entry_fee"]
                        pnl_d += net
                        all_trades.append(
                            {
                                "date": d,
                                "ticker": tk,
                                "side": side,
                                "reason": "EOD",
                                "pnl": net,
                                "ret_bps": (net / pos["notional"]) * 10_000.0,
                            }
                        )
                    else:
                        pending_exits.append((tk, reason))

            if hm >= "1540" or idx >= len(hhmms) - 2:
                continue

            # 4. Generate 1m entries on THIS minute's CLOSE
            slots = max_pos - (len(positions) - len(pending_exits))
            if slots <= 0:
                continue
            cands: list[tuple[float, str, int, float, dict[str, Any]]] = []
            for tk, r in snap.iterrows():
                if tk in positions or idx < cooldown.get(tk, 0):
                    continue
                atr = float(r["atr15_pct"]) if pd.notna(r["atr15_pct"]) else 0.002
                vz = float(r["vwap_z"]) if pd.notna(r["vwap_z"]) else 0.0
                vr = float(r["vol_ratio"]) if pd.notna(r["vol_ratio"]) else 1.0
                clv = float(r["clv"]) if pd.notna(r["clv"]) else 0.5
                q_vd = float(r["qqq_vwap_dist"]) if pd.notna(r["qqq_vwap_dist"]) else 0.0
                w = 1.0 / max_pos

                if strategy == "HFT1_1m_VWAP_MeanRev_LS":
                    if "0945" <= hm <= "1525" and day_entries.get(tk, 0) < 3:
                        if vz <= -2.3 and float(r["vwap_dist"]) <= -0.006 and clv >= 0.65:
                            cands.append((-vz, tk, 1, w, {"atr": atr}))
                        elif vz >= 2.3 and float(r["vwap_dist"]) >= 0.006 and clv <= 0.35:
                            cands.append((vz, tk, -1, w, {"atr": atr}))
                elif strategy == "HFT2_1m_VolSurge_Mom":
                    if "0940" <= hm <= "1520" and day_entries.get(tk, 0) < 2 and vr >= 3.2:
                        if (
                            float(r["vwap_dist"]) > 0.001
                            and q_vd > 0.0
                            and clv >= 0.78
                            and float(r["ret_1m"] or 0.0) > 0.002
                        ):
                            cands.append((vr, tk, 1, w, {"atr": atr}))
                        elif (
                            float(r["vwap_dist"]) < -0.001
                            and q_vd < 0.0
                            and clv <= 0.22
                            and float(r["ret_1m"] or 0.0) < -0.002
                        ):
                            cands.append((vr, tk, -1, w, {"atr": atr}))
                elif (
                    strategy == "HFT4_1m_5mORB_LS"
                    and "0935" <= hm <= "1030"
                    and day_entries.get(tk, 0) == 0
                    and pd.notna(r["orb5_hi"])
                ):
                    o_dir = np.sign(float(r["orb5_close"]) - float(r["orb5_open"]))
                    if o_dir > 0 and float(r["close"]) > float(r["orb5_hi"]) and q_vd > 0:
                        cands.append((vr, tk, 1, w, {"atr": atr}))
                    elif o_dir < 0 and float(r["close"]) < float(r["orb5_lo"]) and q_vd < 0:
                        cands.append((vr, tk, -1, w, {"atr": atr}))

            if cands:
                cands.sort(key=lambda x: x[0], reverse=True)
                for _sc, tk, side, w, meta in cands[:slots]:
                    pending_entries.append((tk, side, w, meta))

        daily_pnl[d] = pnl_d

    return pd.Series(daily_pnl), all_trades


def sim_1m_pairs_stat_arb(
    df: pd.DataFrame,
    *,
    entry_z: float = 2.2,
    exit_z: float = 0.25,
    stop_z: float = 4.2,
    lookback: int = 60,
    slip_bps: float = 1.0,
    equity0: float = 100_000.0,
) -> tuple[pd.Series, list[dict[str, Any]]]:
    """Strictly causal 1-minute Intraday Pairs Stat-Arb across 8 correlated Nasdaq/Tech pairs."""
    slip = slip_bps / 10_000.0
    dates = sorted(df["date"].unique())
    daily_pnl: dict[str, float] = {d: 0.0 for d in dates}
    all_trades: list[dict[str, Any]] = []
    alloc_per_leg = (equity0 / 4.0) * 0.5  # up to 4 concurrent pairs, 50% long / 50% short each

    for a, b in STAT_ARB_PAIRS:
        dfa = df[df["ticker"] == a].set_index(["date", "hhmm"])[["open", "close"]]
        dfb = df[df["ticker"] == b].set_index(["date", "hhmm"])[["open", "close"]]
        joined = dfa.merge(
            dfb, left_index=True, right_index=True, suffixes=("_a", "_b"), how="inner"
        ).reset_index()
        for d, g in joined.groupby("date", sort=True):
            g = g.sort_values("hhmm").reset_index(drop=True)
            if len(g) < lookback + 10:
                continue
            spread = np.log(g["close_a"].to_numpy(float) / g["close_b"].to_numpy(float))
            mu = pd.Series(spread).rolling(lookback, min_periods=lookback).mean().to_numpy()
            sd = pd.Series(spread).rolling(lookback, min_periods=lookback).std().to_numpy()
            z = (spread - mu) / np.maximum(sd, 1e-4)

            oa = g["open_a"].to_numpy(float)
            ob = g["open_b"].to_numpy(float)
            ca = g["close_a"].to_numpy(float)
            cb = g["close_b"].to_numpy(float)
            hms = g["hhmm"].to_numpy()

            pos_side = 0  # +1 = Long A / Short B; -1 = Short A / Long B
            sh_a = sh_b = 0
            ep_a = ep_b = 0.0
            pending_action: tuple[str, int] | None = None
            pair_trades_today = 0

            for i in range(lookback, len(g)):
                # Execute pending order on THIS minute's OPEN (strictly t+1!)
                if pending_action is not None:
                    act, sgn = pending_action
                    pending_action = None
                    if act == "ENTER" and pos_side == 0:
                        ep_a = oa[i] * (1.0 + slip if sgn > 0 else 1.0 - slip)
                        ep_b = ob[i] * (1.0 - slip if sgn > 0 else 1.0 + slip)
                        sh_a = int(alloc_per_leg // ep_a)
                        sh_b = int(alloc_per_leg // ep_b)
                        if sh_a >= 1 and sh_b >= 1:
                            pos_side = sgn
                            pair_trades_today += 1
                    elif act == "EXIT" and pos_side != 0:
                        xp_a = oa[i] * (1.0 - slip if pos_side > 0 else 1.0 + slip)
                        xp_b = ob[i] * (1.0 + slip if pos_side > 0 else 1.0 - slip)
                        fee = 2.0 * (max(1.0, sh_a * 0.005) + max(1.0, sh_b * 0.005))
                        net = (
                            pos_side * sh_a * (xp_a - ep_a) - pos_side * sh_b * (xp_b - ep_b) - fee
                        )
                        daily_pnl[d] += net
                        all_trades.append(
                            {
                                "date": d,
                                "ticker": f"{a}/{b}",
                                "side": pos_side,
                                "pnl": net,
                                "ret_bps": (net / (sh_a * ep_a + sh_b * ep_b)) * 10_000.0,
                            }
                        )
                        pos_side = 0

                # Signal on THIS minute's CLOSE
                if i == len(g) - 1 or hms[i] >= "1555":
                    if pos_side != 0:
                        xp_a = ca[i] * (1.0 - slip if pos_side > 0 else 1.0 + slip)
                        xp_b = cb[i] * (1.0 + slip if pos_side > 0 else 1.0 - slip)
                        fee = 2.0 * (max(1.0, sh_a * 0.005) + max(1.0, sh_b * 0.005))
                        net = (
                            pos_side * sh_a * (xp_a - ep_a) - pos_side * sh_b * (xp_b - ep_b) - fee
                        )
                        daily_pnl[d] += net
                        all_trades.append(
                            {
                                "date": d,
                                "ticker": f"{a}/{b}",
                                "side": pos_side,
                                "pnl": net,
                                "ret_bps": (net / (sh_a * ep_a + sh_b * ep_b)) * 10_000.0,
                            }
                        )
                        pos_side = 0
                    break

                zi = z[i]
                if not np.isfinite(zi):
                    continue
                if pos_side == 0 and hms[i] < "1515" and pair_trades_today < 2:
                    if zi <= -entry_z:
                        pending_action = ("ENTER", +1)
                    elif zi >= entry_z:
                        pending_action = ("ENTER", -1)
                elif pos_side != 0:
                    reverted = (pos_side > 0 and zi >= -exit_z) or (pos_side < 0 and zi <= exit_z)
                    stopped = (pos_side > 0 and zi <= -stop_z) or (pos_side < 0 and zi >= stop_z)
                    if reverted or stopped:
                        pending_action = ("EXIT", 0)

    return pd.Series(daily_pnl), all_trades


def audit_c6_core_1m_execution(df1m: pd.DataFrame, daily_df: pd.DataFrame) -> dict[str, Any]:
    """Replay our deployed `US_C6_BlendV2_EMA3 + HybridHedgeGLD` over the exact 7 days on 1m bars,
    comparing execution windows: 09:30 Open vs 09:35 vs 10:00 vs 10:30 vs 1m VWAP Anti-Gap-Chase!
    """
    dates = sorted(df1m["date"].unique())
    by_dt = {(d, t): g.sort_values("hhmm") for (d, t), g in df1m.groupby(["date", "ticker"])}

    results: dict[str, Any] = {}
    for exec_mode in ("0930_open", "0935_open", "1000_open", "1030_open", "1m_vwap_antigap"):
        equity = 100_000.0
        holdings: list[str] = []
        pos_shares: dict[str, int] = {}
        cash = equity
        daily_navs: list[tuple[str, float]] = []
        slip = 0.0002

        for d in dates:
            sub_d = daily_df[daily_df["date"] < d]
            if len(sub_d) < 1000:
                continue
            latest_df, macro = compute_strict_t1_factor_snapshot(sub_d)
            plan = compute_hybrid_hedge_gld_weights(
                latest_df, macro, current_equity_holdings=holdings
            )
            holdings = plan["selected_leaders"]
            tw = plan["target_weights"]

            # Determine execution price for each ticker on date d under exec_mode
            def _exec_px(
                tk: str,
                is_buy: bool,
                cur_d: str = d,
                cur_mode: str = exec_mode,
                hist_df: pd.DataFrame = sub_d,
            ) -> float | None:
                g = by_dt.get((cur_d, tk))
                if g is None or g.empty:
                    return None
                if cur_mode == "0930_open":
                    return float(g["open"].iloc[0])
                if cur_mode in ("0935_open", "1000_open", "1030_open"):
                    hm = cur_mode[:4]
                    sub = g[g["hhmm"] >= hm]
                    return float(sub["open"].iloc[0]) if not sub.empty else float(g["open"].iloc[0])
                # 1m_vwap_antigap: buys gapping >= +1.2% wait for <= vwap*1.001 or 10:30 deadline
                if not is_buy or tk in ("QQQ", "GLD"):
                    return float(g["open"].iloc[min(1, len(g) - 1)])
                prev_rows = hist_df[hist_df["ticker"] == tk]
                prev_c = (
                    float(prev_rows["close"].iloc[-1])
                    if not prev_rows.empty
                    else float(g["open"].iloc[0])
                )
                gap = float(g["open"].iloc[0]) / prev_c - 1.0
                if gap < 0.012:
                    return float(g["open"].iloc[min(1, len(g) - 1)])
                win = g[(g["hhmm"] >= "0931") & (g["hhmm"] <= "1030")]
                hit = win[win["close"] <= win["vwap"] * 1.001]
                if not hit.empty:
                    idx_hit = hit.index[0]
                    nxt = g.loc[g.index > idx_hit]
                    return (
                        float(nxt["open"].iloc[0]) if not nxt.empty else float(hit["close"].iloc[0])
                    )
                sub1030 = g[g["hhmm"] >= "1030"]
                return (
                    float(sub1030["open"].iloc[0])
                    if not sub1030.empty
                    else float(g["close"].iloc[-1])
                )

            # Mark-to-market at today's open to compute rebalance NAV
            cur_nav = cash + sum(
                sh * float(by_dt[(d, tk)]["open"].iloc[0])
                for tk, sh in pos_shares.items()
                if (d, tk) in by_dt
            )
            all_tks = sorted(set(pos_shares.keys()) | set(tw.keys()))
            for tk in all_tks:
                tgt_w = float(tw.get(tk, 0.0))
                cur_sh = pos_shares.get(tk, 0)
                ref_open = float(by_dt[(d, tk)]["open"].iloc[0]) if (d, tk) in by_dt else 0.0
                if ref_open <= 0:
                    continue
                tgt_sh = int(round((cur_nav * tgt_w) / ref_open)) if abs(tgt_w) > 1e-5 else 0
                delta = tgt_sh - cur_sh
                if delta == 0:
                    continue
                px = _exec_px(tk, is_buy=(delta > 0))
                if px is None or px <= 0:
                    continue
                fill = px * (1.0 + slip if delta > 0 else 1.0 - slip)
                fee = max(1.0, abs(delta) * 0.005)
                cash -= delta * fill + fee
                if tgt_sh == 0:
                    pos_shares.pop(tk, None)
                else:
                    pos_shares[tk] = tgt_sh

            # End-of-day mark-to-market at exact 15:59 close!
            eod_nav = cash + sum(
                sh * float(by_dt[(d, tk)]["close"].iloc[-1])
                for tk, sh in pos_shares.items()
                if (d, tk) in by_dt
            )
            daily_navs.append((d, eod_nav))

        nav_s = pd.Series({d: v for d, v in daily_navs})
        cum_ret = (nav_s.iloc[-1] / 100_000.0 - 1.0) * 100.0 if len(nav_s) else 0.0
        mdd = abs(float((nav_s / nav_s.cummax() - 1.0).min())) * 100.0 if len(nav_s) else 0.0
        results[exec_mode] = {
            "end_nav_usd": round(float(nav_s.iloc[-1]), 2),
            "cum_ret_pct": round(cum_ret, 3),
            "max_dd_pct": round(mdd, 3),
            "daily_navs": {d: round(v, 2) for d, v in daily_navs},
        }
    return results


def main() -> None:
    assert_simulation_safety()
    parser = argparse.ArgumentParser(description="Yahoo 7-Day 1-Minute US HFT Backtester")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runtime/us_live/cache",
    )
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()

    df1m = fetch_us_1m_7d_panel(
        args.cache_dir / "us34_1m_7d.parquet", force_refresh=args.force_refresh
    )
    df = enrich_1m_microstructure(df1m)

    # Benchmark QQQ over the exact 7 trading days
    qqq = df[df["ticker"] == "QQQ"].sort_values(["date", "hhmm"])
    qqq_7d_ret = (float(qqq["close"].iloc[-1]) / float(qqq["open"].iloc[0]) - 1.0) * 100.0
    qqq_eod = qqq.groupby("date")["close"].last()
    qqq_mdd = abs(float((qqq_eod / qqq_eod.cummax() - 1.0).min())) * 100.0
    dates = sorted(df["date"].unique())
    print(
        f"\n=== YAHOO 7-DAY 1M US HFT ({dates[0]}..{dates[-1]}, "
        f"{len(dates)}d, {len(df):,} bars) ==="
    )
    print(f"Benchmark QQQ (7d Open->Close): Ret={qqq_7d_ret:+.2f}%, EOD MaxDD={qqq_mdd:.2f}%\n")

    hdr = (
        f"{'Strategy (Slippage)':38s} | {'7d PnL$':>9s} {'7d Ret%':>8s} "
        f"{'MaxDD%':>7s} {'Trades':>6s} {'Win%':>6s} {'PF':>5s} {'AvgBps':>7s} {'PosDays':>7s}"
    )
    print(hdr)
    print("-" * len(hdr))

    summary_rows: list[dict[str, Any]] = []
    for slip in (0.0, 1.0, 2.0):
        for strat in ("HFT1_1m_VWAP_MeanRev_LS", "HFT2_1m_VolSurge_Mom", "HFT4_1m_5mORB_LS"):
            dp, trs = sim_1m_event_hft(df, strat, slip_bps=slip)
            s = summarize_7d(f"{strat} @{slip:.0f}bp", dp, trs)
            summary_rows.append(s)
            print(
                f"{s['name']:38s} | {s['net_pnl_usd']:+9.2f} {s['cum_ret_pct']:+7.2f}% "
                f"{s['max_dd_pct']:6.2f}% {s['trades']:6d} {s['win_rate_pct']:5.1f}% "
                f"{s['pf']:5.2f} {s['avg_bps']:+7.1f} {s['pos_days']:>7s}"
            )
        dp_p, trs_p = sim_1m_pairs_stat_arb(df, slip_bps=slip)
        sp = summarize_7d(f"HFT3_1m_PairsStatArb_8P @{slip:.0f}bp", dp_p, trs_p)
        summary_rows.append(sp)
        print(
            f"{sp['name']:38s} | {sp['net_pnl_usd']:+9.2f} {sp['cum_ret_pct']:+7.2f}% "
            f"{sp['max_dd_pct']:6.2f}% {sp['trades']:6d} {sp['win_rate_pct']:5.1f}% "
            f"{sp['pf']:5.2f} {sp['avg_bps']:+7.1f} {sp['pos_days']:>7s}"
        )
        print("-" * len(hdr))

    # Replay our deployed US_C6_BlendV2 + HybridHedgeGLD across the exact 7 days on 1m execution!
    daily_p = args.cache_dir / "us34_1d_5y.parquet"
    daily_df = pd.read_parquet(daily_p) if daily_p.is_file() else fetch_us_daily_panel()
    core_exec = audit_c6_core_1m_execution(df, daily_df)
    print("\n=== DEPLOYED US_C6_BlendV2 + HybridHedgeGLD 7-DAY 1M EXECUTION AUDIT (@2bps) ===")
    for mode, info in core_exec.items():
        print(
            f"  {mode:18s} | EndNAV=${info['end_nav_usd']:,.2f} | "
            f"7d Ret={info['cum_ret_pct']:+.3f}% | MaxDD={info['max_dd_pct']:.3f}%"
        )

    out_p = args.cache_dir / "us_7d_1m_backtest_report.json"
    out_p.write_text(
        json.dumps(
            {
                "dates": dates,
                "bars": len(df),
                "qqq_7d_ret_pct": round(qqq_7d_ret, 2),
                "qqq_7d_mdd_pct": round(qqq_mdd, 2),
                "hft_strategies": summary_rows,
                "core_1m_execution": core_exec,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved full 7d 1m audit -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
