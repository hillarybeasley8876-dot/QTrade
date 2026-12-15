"""Read-Only Paper Hong Kong Quant Live Tracker (Core65 Top-8 + Stamp-Free 7500/2840 ETF).

Strictly enforces `LIVE_TRADING_ENABLED=false` (no brokerage login or real orders).

Validated across 4.5 years (2022-06..2026-12) under real HK 0.10% buy/sell stock stamp duty:
- 36-ticker HK Main Board universe (30 liquid Tech/AI + High-Div SOE leaders + 6 stamp-free ETFs)
- Strictly T-1 causal `HK_C6_BlendV2_EMA5` scoring (zero day-D leakage)
- 100% cash-account long-only `Core65_Top8_ETF7500GLD`:
  * Fixed 65% Top-8 Inverse-Vol HK Leaders (threshold m=0.60, MA50 -6% stop -> low stamp drag)
  * Dynamic 35% ZERO-STAMP ETF Overlay (`7500.HK` -2x HSI Inverse Hedge + `2840.HK` Gold)
- 0-5s Yahoo Finance real-time HK quotes + 1m VWAP anti-gap execution guard (09:30-10:15 HKT)
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from qtrade.research.hk_quant_engine import (
    HK_CN_NAME,
    HK_ETF_TICKERS,
    HK_TZ,
    HK_UNIVERSE_36,
    HKPaperPortfolioEngine,
    HKQuantConfig,
    compute_hk_core65_etf_overlay_weights,
    compute_hk_strict_t1_snapshot,
    fetch_hk_daily_panel,
    fetch_hk_live_quotes_with_vwap,
    fetch_hk_southbound_flow_5d,
)
from qtrade.research.strategy_optimization import assert_simulation_safety


def _print_hk_plan_table(
    latest_df: Any,
    plan: dict[str, Any],
    live_map: dict[str, dict[str, Any]],
) -> None:
    now_hk = datetime.now(HK_TZ).strftime("%Y-%m-%d %H:%M:%S")
    ms = plan["macro_state"]
    print(f"\n=== QTrade 港股 Core65 Top-8 + 免印花税ETF对冲引擎 @ {now_hk} HKT ===", flush=True)
    print(
        f"Regime={plan['regime']} | T-1 Close={ms['asof_close_date']} | "
        f"2800.HK={ms['hsi_etf_close']:.2f} (MA20={ms['hsi_ma20']:.2f}, MA50={ms['hsi_ma50']:.2f}, "
        f"Vol20={ms['hsi_vol20'] * 100:.1f}%, DD20={ms['hsi_dd20'] * 100:+.1f}%) | "
        f"2840金ETF>MA50={ms['gld_2840_above50']} | "
        f"Southbound5d={ms.get('southbound_5d_net_buy_m_hkd')}M "
        f"(outflow_boost={ms.get('southbound_boost_applied', 0.0) * 100:+.0f}%)",
        flush=True,
    )
    print(
        f"Target Allocation (100%现金免融资): Top-8龙头={plan['equity_core_weight'] * 100:.1f}% | "
        f"7500.HK(-2x恒指对冲)={plan['inv2_7500_weight'] * 100:.1f}% | "
        f"2840.HK(黄金避险)={plan['gld_2840_weight'] * 100:.1f}% | "
        f"现金={plan['cash_weight'] * 100:.1f}% | 净恒指Beta≈{plan['net_hsi_beta_est'] * 100:.1f}%",
        flush=True,
    )
    hdr = (
        f"{'Rk':>2s} {'Ticker':8s} {'名称':10s} {'现价':>8s} {'涨跌%':>7s} "
        f"{'20日%':>7s} {'年化波':>6s} {'vsMA50':>7s} {'C6得分':>7s} {'目标权重':>8s}"
    )
    print(hdr, flush=True)
    print("-" * (len(hdr) + 6), flush=True)
    tw = plan["target_weights"]
    for idx, r in latest_df.head(15).iterrows():
        tk = str(r["ticker"])
        q = live_map.get(tk, {})
        px = float(q.get("last", r["close"]))
        chg = float(q.get("chg_pct", 0.0))
        w_pct = tw.get(tk, 0.0) * 100.0
        mark = f"{w_pct:+7.2f}%" if w_pct > 1e-4 else "      -"
        print(
            f"{int(idx) + 1:2d} {tk:8s} {HK_CN_NAME.get(tk, tk)[:8]:10s} {px:8.2f} "
            f"{chg:+6.2f}% {float(r['ret20']) * 100:+6.2f}% {float(r['vol20']) * 100:5.1f}% "
            f"{float(r['dist_ma50']) * 100:+6.2f}% {float(r['c6_score']):+7.3f} {mark}",
            flush=True,
        )
    for etf_tk in ("7500.HK", "2840.HK"):
        if etf_tk in tw:
            q = live_map.get(etf_tk, {})
            print(
                f"   {etf_tk:8s} {HK_CN_NAME.get(etf_tk, etf_tk)[:8]:10s} "
                f"{float(q.get('last', 0.0)):8.2f} {float(q.get('chg_pct', 0.0)):+6.2f}% "
                f"{'[免印花税对冲/避险ETF]':27s} {tw[etf_tk] * 100:+7.2f}%",
                flush=True,
            )


def main() -> None:
    assert_simulation_safety()
    parser = argparse.ArgumentParser(
        description="QTrade Read-Only HK Paper Quant Tracker (Core65 Top-8 + 7500/2840 ETF)"
    )
    parser.add_argument("--mode", choices=("scan", "live"), default="scan")
    parser.add_argument("--poll-seconds", type=float, default=3.0)
    parser.add_argument("--max-ticks", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("platform/runtime/hk_live"))
    args = parser.parse_args()

    now_hk_dt = datetime.now(HK_TZ)
    today_hk = now_hk_dt.strftime("%Y-%m-%d")
    day_dir = args.output_dir / today_hk
    day_dir.mkdir(parents=True, exist_ok=True)

    # Persistent continuous ledger lives at output_dir/hk_paper_ledger.json
    ledger_path = args.output_dir / "hk_paper_ledger.json"
    ev_path = day_dir / "hk_events.jsonl"
    plan_path = day_dir / "hk_c6_plan.json"

    cfg = HKQuantConfig()
    engine = HKPaperPortfolioEngine(
        opening_cash_hkd=1_000_000.0,
        config=cfg,
        ledger_path=ledger_path,
        events_path=ev_path,
    )
    if engine.load_existing_ledger():
        print(
            f"Resumed HK paper ledger: cash=HK${engine.cash_hkd:,.2f}, "
            f"open={list(engine.positions.keys())}, closed={len(engine.closed_trades)}",
            flush=True,
        )

    all_tickers = tuple(t for t, _, _ in HK_UNIVERSE_36)
    # Exclude today_hk if running before/during today's live session so signals remain strictly T-1
    exclude_d = today_hk if now_hk_dt.strftime("%H%M") < "1615" else None
    daily_df = fetch_hk_daily_panel(all_tickers, range_str="1y", exclude_date=exclude_d)
    latest_df, macro_state = compute_hk_strict_t1_snapshot(daily_df)
    sb_state = fetch_hk_southbound_flow_5d(
        asof_date=str(macro_state["asof_close_date"]),
        lookback_days=cfg.southbound_lookback_days,
    )

    cur_eq = [
        tk
        for tk, p in engine.positions.items()
        if tk not in HK_ETF_TICKERS and int(p.get("shares", 0)) > 0
    ]
    plan = compute_hk_core65_etf_overlay_weights(
        latest_df,
        macro_state,
        current_equity_holdings=cur_eq,
        southbound_state=sb_state,
        config=cfg,
    )
    live_init = fetch_hk_live_quotes_with_vwap(all_tickers)
    _print_hk_plan_table(latest_df, plan, live_init)

    plan_payload = {
        "generated_at_hk": datetime.now(HK_TZ).isoformat(),
        "hk_trading_date": today_hk,
        "mode": "READ_ONLY_PAPER_SIMULATION",
        "live_trading_enabled": False,
        "plan": plan,
        "top15_rankings": latest_df.head(15).to_dict(orient="records"),
    }
    plan_path.write_text(json.dumps(plan_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "latest_hk_plan.json").write_text(
        json.dumps(plan_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSaved HK C6 plan -> {plan_path}", flush=True)
    if args.mode == "scan":
        return

    active_watchlist = sorted(
        set(plan["target_weights"].keys())
        | set(engine.positions.keys())
        | {"2800.HK", "3033.HK", "2840.HK", "7500.HK"}
    )
    print(
        f"Starting HK 3s live paper tracker (LIVE_TRADING_ENABLED=false) on "
        f"{len(active_watchlist)} active symbols: {', '.join(active_watchlist)}",
        flush=True,
    )

    tick = 0
    while True:
        live = fetch_hk_live_quotes_with_vwap(active_watchlist)
        now_dt = datetime.now(HK_TZ)
        cur_date = now_dt.strftime("%Y-%m-%d")
        cur_hhmm = now_dt.strftime("%H%M")
        now_str = now_dt.strftime("%H:%M:%S")

        events = engine.step_rebalance(
            plan,
            live,
            trading_date_hk=cur_date,
            now_hhmm_hk=cur_hhmm,
            now_hk=now_str,
        )
        for ev in events:
            print("  [HK C6 PAPER EXEC]", json.dumps(ev, ensure_ascii=False), flush=True)

        ledger = engine.persist_ledger(live, plan)
        if tick % 6 == 0 or events:
            src_tag = next((q.get("source", "?") for q in live.values()), "?")
            pos_str = " | ".join(
                f"{p['ticker']}:{p['shares']}@{p['last_px']}({p['unrealized_pct']:+.2f}%)"
                for p in ledger["open_positions"]
            )
            print(
                f"[{now_str} {src_tag} {plan['regime']}] HK PaperNAV=HK${ledger['nav_hkd']:,.2f} "
                f"({ledger['total_pnl_hkd']:+,.2f} / {ledger['total_return_pct']:+.2f}%) "
                f"HSI:{ledger['hsi_2800_chg_pct']:+.2f}% "
                f"HSTECH:{ledger['hstech_3033_chg_pct']:+.2f}% | {pos_str}",
                flush=True,
            )

        tick += 1
        if args.max_ticks > 0 and tick >= args.max_ticks:
            break
        if cur_hhmm >= "1610":
            print("HK market closed (16:10 HKT); final paper ledger persisted.", flush=True)
            break
        time.sleep(max(2.0, args.poll_seconds))


if __name__ == "__main__":
    main()
