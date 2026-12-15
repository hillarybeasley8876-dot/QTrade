"""CLI for QTrade Read-Only Intraday Live Tracking & Post-Close 1m Factor Sync.

Strictly enforces `LIVE_TRADING_ENABLED=false` (read-only alerts & paper simulation only).

Examples:
  # 1. Instant one-shot live/latest snapshot + Exec_v5d & T+0 ETF status table:
  LIVE_TRADING_ENABLED=false PYTHONPATH="platform/src:platform" \\
    .venv/bin/python platform/scripts/run_intraday_live_tracker.py --mode snapshot

  # 2. Continuous 3-second intraday tracking loop (09:24-15:02 Asia/Shanghai):
  LIVE_TRADING_ENABLED=false PYTHONPATH="platform/src:platform" \\
    .venv/bin/python platform/scripts/run_intraday_live_tracker.py --mode live --poll-seconds 3

  # 3. Post-close 1m bar pull & HF16 + HF2 factor lake incremental update:
  LIVE_TRADING_ENABLED=false PYTHONPATH="platform/src:platform" \\
    .venv/bin/python platform/scripts/run_intraday_live_tracker.py --mode postclose-hf \\
    --symbols sh600519,sh518880,sh513100 --output-dir platform/runtime/intraday_hf
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from qtrade.research.intraday_live_tracker import (
    DEFAULT_T0_WATCHLIST,
    SHANGHAI_TZ,
    IntradayLiveTracker,
    IntradayTrackerConfig,
    fetch_realtime_batch_snapshots,
    is_ashare_trading_window,
    load_planned_orders_from_json,
    sync_postclose_minute_factors,
)
from qtrade.research.strategy_optimization import assert_simulation_safety


def _print_snapshot_table(tracker: IntradayLiveTracker, snaps: dict) -> None:
    now_s = datetime.now(SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n=== QTrade Intraday Live Monitor (READ-ONLY PAPER) @ {now_s} ===", flush=True)
    header = (
        f"{'Symbol':10s} {'Name':10s} {'Time':8s} {'Last':>8s} {'Gap%':>7s} "
        f"{'Chg%':>7s} {'VWAP':>8s} {'DevVWAP':>8s} {'Seal':6s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for sym in tracker.all_tracked_symbols:
        sp = snaps.get(sym)
        if sp is None:
            print(f"{sym:10s} (no quote)", flush=True)
            continue
        seal = "LU" if sp.is_limit_up_sealed else ("LD" if sp.is_limit_down_sealed else "-")
        print(
            f"{sp.symbol:10s} {sp.name[:8]:10s} {sp.quote_hhmmss:8s} "
            f"{sp.last_px:8.3f} {sp.open_gap * 100:+6.2f}% "
            f"{sp.pct_change * 100:+6.2f}% {sp.running_vwap:8.3f} "
            f"{sp.dev_vs_vwap * 10000:+6.1f}bp {seal:6s}",
            flush=True,
        )


def main() -> None:
    assert_simulation_safety()
    parser = argparse.ArgumentParser(description="QTrade Read-Only Intraday Live Tracker")
    parser.add_argument(
        "--mode",
        choices=("snapshot", "live", "postclose-hf"),
        default="snapshot",
    )
    parser.add_argument(
        "--plan-file",
        type=Path,
        default=Path("platform/runtime/opt_backtest/latest_next_open_plans.json"),
    )
    parser.add_argument(
        "--symbols",
        type=str,
        default=",".join(DEFAULT_T0_WATCHLIST),
        help="Comma-separated T+0 ETF/CB/stock watchlist (e.g. sh518880,sh513100,sh600519)",
    )
    parser.add_argument("--poll-seconds", type=float, default=3.0)
    parser.add_argument("--max-ticks", type=int, default=0, help="0 = run full trading day")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("platform/runtime/intraday_live"),
    )
    parser.add_argument(
        "--account",
        type=str,
        default="top20_100w_5d_drop2_plan",
        help="Account plan key to filter from plan-file (use 'all' for every plan)",
    )
    parser.add_argument("--period", choices=("m1", "m5"), default="m1")
    args = parser.parse_args()

    watchlist = [s.strip().lower() for s in args.symbols.split(",") if s.strip()]
    all_orders = load_planned_orders_from_json(args.plan_file)
    planned_orders = (
        all_orders
        if args.account.lower() == "all"
        else [o for o in all_orders if o.account == args.account]
    )

    if args.mode == "postclose-hf":
        all_syms = list(dict.fromkeys([o.symbol for o in planned_orders] + watchlist))
        receipt = sync_postclose_minute_factors(
            all_syms,
            args.output_dir,
            period=args.period,
            count=240 if args.period == "m1" else 320,
        )
        print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)
        return

    day_dir = args.output_dir / datetime.now(SHANGHAI_TZ).strftime("%Y-%m-%d")
    tracker = IntradayLiveTracker(
        planned_orders=planned_orders,
        t0_watchlist=watchlist,
        config=IntradayTrackerConfig(poll_interval_seconds=args.poll_seconds),
        log_dir=day_dir,
    )

    if args.mode == "snapshot":
        snaps = fetch_realtime_batch_snapshots(tracker.all_tracked_symbols)
        _print_snapshot_table(tracker, snaps)
        events = tracker.process_snapshots(snaps)
        if events:
            print("\n=== Active Advisories / Signals ===", flush=True)
            for ev in events:
                print(" ", json.dumps(ev, ensure_ascii=False), flush=True)
        return

    # Continuous live tracking loop (read-only)
    tick_i = 0
    print(
        f"Starting QTrade Read-Only Intraday Live Tracker: {len(planned_orders)} planned orders, "
        f"{len(watchlist)} T+0 symbols, poll={args.poll_seconds}s, log_dir={day_dir}",
        flush=True,
    )
    while True:
        if args.max_ticks == 0 and not is_ashare_trading_window():
            now_s = datetime.now(SHANGHAI_TZ).strftime("%H:%M:%S")
            print(
                f"[{now_s}] Outside A-share trading window (09:24-15:02). Waiting 30s...",
                flush=True,
            )
            time.sleep(30)
            continue
        snaps = fetch_realtime_batch_snapshots(tracker.all_tracked_symbols)
        events = tracker.process_snapshots(snaps)
        if tick_i % 10 == 0:
            _print_snapshot_table(tracker, snaps)
        for ev in events:
            print("  [SIGNAL]", json.dumps(ev, ensure_ascii=False), flush=True)
        tick_i += 1
        if args.max_ticks > 0 and tick_i >= args.max_ticks:
            break
        time.sleep(max(1.0, args.poll_seconds))


if __name__ == "__main__":
    main()
