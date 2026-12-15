"""Read-Only Paper US Nasdaq Quant Live Tracker (C6_BlendV2_EMA3 + HybridHedgeGLD).

Strictly enforces `LIVE_TRADING_ENABLED=false` (no brokerage login or real orders).

Upgraded from retired naive ORB v1 (IS -3.8% / OOS -3.7%) to the 4.5-year / 2-year Blind OOS
verified `US_C6_BlendV2_EMA3_HybridHedgeGLD` engine:
- 34-ticker US Nasdaq-100 / Tech Leaders + Macro Benchmarks (SPY, QQQ, GLD, TLT)
- Strictly T-1 causal C6_BlendV2_EMA3 multi-factor scoring (zero day-D leakage)
- Zero-phase-luck hysteresis Top-6 selection (m=0.40, MA50 -5% stop, inverse-vol sizing)
- Three-state HybridHedgeGLD regime controller (QQQ MA20/MA50/DD20 + Short QQQ + GLD)
- 0-5s Yahoo Finance quotes + 1m running VWAP anti-gap execution window (09:30-10:30 EST)
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from qtrade.research.strategy_optimization import assert_simulation_safety
from qtrade.research.us_quant_engine import (
    NY_TZ,
    SHANGHAI_TZ,
    TICKER_CN_NAME,
    TRADEABLE_TICKERS,
    US_UNIVERSE_34,
    USPaperPortfolioEngine,
    USQuantConfig,
    compute_hybrid_hedge_gld_weights,
    compute_strict_t1_factor_snapshot,
    fetch_us_daily_panel,
    fetch_us_live_quotes_with_vwap,
    fetch_us_recent_hf_struct3,
    fetch_us_upcoming_earnings_tickers,
)


def _print_plan_table(
    latest_df: Any,
    plan: dict[str, Any],
    live_map: dict[str, dict[str, Any]],
) -> None:
    now_sh = datetime.now(SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M:%S")
    ms = plan["macro_state"]
    print(
        f"\n=== QTrade 美股 {plan['strategy']} 实时量化面板 @ {now_sh} ===",
        flush=True,
    )
    print(
        f"Regime={plan['regime']} | T-1 Close={ms['asof_close_date']} | "
        f"HF_Struct3={'ON' if ms.get('hf_struct3_active') else 'OFF'} "
        f"({ms.get('hf_struct3_weight', 0.0) * 100:.0f}%, {ms.get('hf_struct3_source', 'none')}) | "
        f"EarnShield={'ON' if ms.get('earnings_shield_active') else 'OFF'} "
        f"(shielded={ms.get('earnings_shielded_tickers', [])}) | "
        f"QQQ={ms['qqq_close']:.2f} (MA20={ms['qqq_ma20']:.2f}, MA50={ms['qqq_ma50']:.2f}, "
        f"Vol20={ms['qqq_vol20'] * 100:.1f}%, DD20={ms['qqq_dd20'] * 100:+.1f}%) | "
        f"GLD>MA50={ms['gld_above50']}",
        flush=True,
    )
    print(
        f"Target Allocation: LongLeaders={plan['gross_long_equity_weight'] * 100:.1f}% | "
        f"ShortQQQ_Hedge={plan['short_qqq_hedge_weight'] * 100:.1f}% | "
        f"GLD_SafeHaven={plan['gld_safe_haven_weight'] * 100:.1f}% | "
        f"NetEquityBeta≈{plan['net_equity_exposure'] * 100:.1f}%",
        flush=True,
    )
    hdr = (
        f"{'Rk':>2s} {'Ticker':6s} {'名称':10s} {'现价':>8s} {'涨跌%':>7s} {'vsVWAP':>7s} "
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
        dvw = float(q.get("dev_vs_vwap_pct", 0.0))
        w_pct = tw.get(tk, 0.0) * 100.0
        mark = f"{w_pct:+7.2f}%" if abs(w_pct) > 1e-4 else "      -"
        print(
            f"{int(idx) + 1:2d} {tk:6s} {TICKER_CN_NAME.get(tk, tk)[:8]:10s} {px:8.2f} "
            f"{chg:+6.2f}% {dvw:+6.2f}% {float(r['ret20']) * 100:+6.2f}% "
            f"{float(r['vol20']) * 100:5.1f}% {float(r['dist_ma50']) * 100:+6.2f}% "
            f"{float(r['c6_score']):+7.3f} {mark}",
            flush=True,
        )
    for hedge_tk in ("QQQ", "GLD"):
        if hedge_tk in tw:
            q = live_map.get(hedge_tk, {})
            print(
                f"   {hedge_tk:6s} {TICKER_CN_NAME.get(hedge_tk, hedge_tk)[:8]:10s} "
                f"{float(q.get('last', 0.0)):8.2f} {float(q.get('chg_pct', 0.0)):+6.2f}% "
                f"{float(q.get('dev_vs_vwap_pct', 0.0)):+6.2f}%  "
                f"{'[对冲/避险腿]':28s} {tw[hedge_tk] * 100:+7.2f}%",
                flush=True,
            )


def main() -> None:
    assert_simulation_safety()
    parser = argparse.ArgumentParser(
        description="QTrade Read-Only US Nasdaq Quant Tracker (C6_BlendV2_EMA3 + HybridHedgeGLD)"
    )
    parser.add_argument("--mode", choices=("scan", "live"), default="scan")
    parser.add_argument("--poll-seconds", type=float, default=3.0)
    parser.add_argument("--max-ticks", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("platform/runtime/us_live"))
    args = parser.parse_args()

    now_ny = datetime.now(NY_TZ)
    today_ny = now_ny.strftime("%Y-%m-%d")
    day_dir = args.output_dir / today_ny
    day_dir.mkdir(parents=True, exist_ok=True)

    ev_path = day_dir / "us_events.jsonl"
    # Continuous multi-day ledger lives at output_dir/us_paper_ledger.json
    ledger_path = args.output_dir / "us_paper_ledger.json"
    if not ledger_path.is_file():
        prior_ledgers = sorted(args.output_dir.glob("*/us_paper_ledger.json"))
        if prior_ledgers:
            ledger_path.write_text(prior_ledgers[-1].read_text(encoding="utf-8"), encoding="utf-8")
    plan_path = day_dir / "us_c6_plan.json"

    cfg = USQuantConfig()
    engine = USPaperPortfolioEngine(
        opening_cash_usd=100_000.0,
        config=cfg,
        ledger_path=ledger_path,
        events_path=ev_path,
    )
    resumed = engine.load_existing_ledger()
    if resumed:
        print(
            f"Resumed existing US paper ledger: cash=${engine.cash_usd:,.2f}, "
            f"open={list(engine.positions.keys())}, closed={len(engine.closed_trades)}, "
            f"last_rebal={engine.last_rebalance_date or 'NONE'}",
            flush=True,
        )

    # Exclude today_ny only while US regular session is not yet settled (< 16:05 EST)
    exclude_d = today_ny if now_ny.strftime("%H%M") < "1605" else None
    all_tickers = tuple(t for t, _, _ in US_UNIVERSE_34)
    daily_df = fetch_us_daily_panel(all_tickers, range_str="1y", exclude_date=exclude_d)
    asof_d = str(daily_df[daily_df["ticker"] == "QQQ"]["date"].max())
    hf_df, hf_src = fetch_us_recent_hf_struct3(TRADEABLE_TICKERS, asof_date=asof_d)
    latest_df, macro_state = compute_strict_t1_factor_snapshot(
        daily_df,
        hf_daily_df=hf_df,
        hf_weight=cfg.hf_struct3_weight,
        hf_source=hf_src,
    )

    cur_eq_holdings = [
        tk
        for tk, p in engine.positions.items()
        if tk not in {"SPY", "QQQ", "GLD", "TLT"} and int(p.get("shares", 0)) > 0
    ]
    earn_blackout, earn_src = fetch_us_upcoming_earnings_tickers(
        TRADEABLE_TICKERS,
        trading_date_ny=today_ny,
        lookahead_days=cfg.earnings_lookahead_days,
    )
    plan = compute_hybrid_hedge_gld_weights(
        latest_df,
        macro_state,
        current_equity_holdings=cur_eq_holdings,
        earnings_blackout_tickers=earn_blackout,
        earnings_shield_source=earn_src,
        config=cfg,
    )

    live_init = fetch_us_live_quotes_with_vwap(all_tickers)
    _print_plan_table(latest_df, plan, live_init)

    plan_payload = {
        "generated_at_shanghai": datetime.now(SHANGHAI_TZ).isoformat(),
        "ny_trading_date": today_ny,
        "mode": "READ_ONLY_PAPER_SIMULATION",
        "live_trading_enabled": False,
        "plan": plan,
        "top15_rankings": latest_df.head(15).to_dict(orient="records"),
    }
    plan_path.write_text(json.dumps(plan_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved US C6 plan -> {plan_path}", flush=True)
    if args.mode == "scan":
        return

    # Active polling watchlist: Benchmarks + Target Positions + Any Open Positions
    active_watchlist = sorted(
        set(plan["target_weights"].keys())
        | set(engine.positions.keys())
        | {"SPY", "QQQ", "GLD", "TLT"}
    )
    print(
        f"Starting 3s live paper tracker (LIVE_TRADING_ENABLED=false) on "
        f"{len(active_watchlist)} active symbols: {', '.join(active_watchlist)}",
        flush=True,
    )

    tick = 0
    while True:
        live = fetch_us_live_quotes_with_vwap(active_watchlist)
        now_ny_dt = datetime.now(NY_TZ)
        cur_ny_date = now_ny_dt.strftime("%Y-%m-%d")
        cur_hhmm_ny = now_ny_dt.strftime("%H%M")
        now_sh = datetime.now(SHANGHAI_TZ).strftime("%H:%M:%S")

        events = engine.step_rebalance(
            plan,
            live,
            trading_date_ny=cur_ny_date,
            now_hhmm_ny=cur_hhmm_ny,
            now_sh=now_sh,
        )
        for ev in events:
            print("  [US C6 PAPER EXEC]", json.dumps(ev, ensure_ascii=False), flush=True)

        ledger = engine.persist_ledger(live, plan)
        if tick % 6 == 0 or events:
            src_tag = next((q.get("source", "?") for q in live.values()), "?")
            pos_str = " | ".join(
                f"{p['ticker']}:{p['shares']:+d}@{p['last_px']}({p['unrealized_pct']:+.2f}%)"
                for p in ledger["open_positions"]
            )
            print(
                f"[{now_sh} {src_tag} {plan['regime']}] PaperNAV=${ledger['nav_usd']:,.2f} "
                f"({ledger['total_pnl_usd']:+,.2f} / {ledger['total_return_pct']:+.2f}%) "
                f"QQQ:{ledger['qqq_chg_pct']:+.2f}% GLD:{ledger['gld_chg_pct']:+.2f}% | {pos_str}",
                flush=True,
            )

        tick += 1
        if args.max_ticks > 0 and tick >= args.max_ticks:
            break
        if cur_hhmm_ny >= "1605":
            print("US market closed (16:05 EST); final paper ledger persisted.", flush=True)
            break
        time.sleep(max(2.0, args.poll_seconds))


if __name__ == "__main__":
    main()
