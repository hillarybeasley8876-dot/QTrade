"""Unit tests for QTrade Read-Only Intraday Live Tracker & Post-Close 1m Factor Sync."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from qtrade.research.intraday_live_tracker import (
    IntradayLiveTracker,
    IntradaySnapshot,
    IntradayTrackerConfig,
    PlannedOrder,
    parse_tencent_mkline_bars,
    parse_tencent_realtime_payload,
)
from qtrade.research.minute_bar_pipeline import (
    HF2_SMART_MICROSTRUCTURE_FACTORS,
    HF16_MICROSTRUCTURE_FACTORS,
    compute_hf2_smart_daily_factors,
    compute_intraday_microstructure_daily_factors,
)


def _mk_snapshot(
    symbol: str,
    hhmmss: str,
    *,
    last_px: float,
    prev_close: float = 10.0,
    open_px: float = 10.0,
    running_vwap: float = 10.0,
    high_px: float | None = None,
    low_px: float | None = None,
    is_lu: bool = False,
    is_ld: bool = False,
) -> IntradaySnapshot:
    return IntradaySnapshot(
        symbol=symbol,
        name=symbol.upper(),
        quote_date="2026-12-14",
        quote_hhmmss=hhmmss,
        last_px=last_px,
        prev_close=prev_close,
        open_px=open_px,
        high_px=high_px if high_px is not None else max(open_px, last_px),
        low_px=low_px if low_px is not None else min(open_px, last_px),
        cum_volume_shares=1_000_000.0,
        cum_amount_cny=running_vwap * 1_000_000.0,
        running_vwap=running_vwap,
        open_gap=open_px / prev_close - 1.0,
        pct_change=last_px / prev_close - 1.0,
        dev_vs_vwap=last_px / running_vwap - 1.0,
        bid1_px=last_px,
        bid1_vol=0.0 if is_ld else 100.0,
        ask1_px=last_px,
        ask1_vol=0.0 if is_lu else 100.0,
        limit_up=round(prev_close * 1.1, 2),
        limit_down=round(prev_close * 0.9, 2),
        is_limit_up_sealed=is_lu,
        is_limit_down_sealed=is_ld,
    )


def test_parse_tencent_realtime_payload_vwap_and_limit_seal() -> None:
    fields = ["0"] * 52
    fields[1] = "测试股票"
    fields[3] = "11.00"  # last == limit_up
    fields[4] = "10.00"  # pre_close
    fields[5] = "10.50"  # open (+5%)
    fields[6] = "10000"  # lots -> 1,000,000 shares
    fields[9] = "11.00"
    fields[10] = "500"
    fields[19] = "0.00"
    fields[20] = "0"  # ask1_vol == 0 -> sealed limit-up!
    fields[30] = "20261214093500"
    fields[33] = "11.00"
    fields[34] = "10.40"
    fields[35] = "11.00/10000/10750000"  # exact RMB amount -> vwap = 10.75
    fields[47] = "11.00"
    fields[48] = "9.00"
    raw = f'v_sh600001="{"~".join(fields)}";\n'

    parsed = parse_tencent_realtime_payload(raw)
    assert "sh600001" in parsed
    sp = parsed["sh600001"]
    assert abs(sp.running_vwap - 10.75) < 1e-4
    assert abs(sp.open_gap - 0.05) < 1e-5
    assert sp.is_limit_up_sealed is True
    assert sp.is_limit_down_sealed is False


def test_exec_v5d_anti_gap_buy_state_machine_and_t0_signals(tmp_path: Path) -> None:
    orders = [
        PlannedOrder(symbol="sh600001", side="BUY", quantity=1000),  # gap-up >= +1.2% -> delay!
        PlannedOrder(symbol="sh600002", side="BUY", quantity=1000),  # normal gap -> immediate!
        PlannedOrder(symbol="sh600003", side="SELL", quantity=1000),  # sell -> immediate open!
    ]
    tracker = IntradayLiveTracker(
        planned_orders=orders,
        t0_watchlist=["sh518880"],
        config=IntradayTrackerConfig(anti_gap_buy_threshold=0.012, buy_pullback_vs_vwap=-0.002),
        log_dir=tmp_path,
    )

    # Tick 1: 09:30 open
    ev1 = tracker.process_snapshots(
        {
            "sh600001": _mk_snapshot(
                "sh600001", "093000", last_px=10.30, open_px=10.30, running_vwap=10.30
            ),
            "sh600002": _mk_snapshot(
                "sh600002", "093000", last_px=10.05, open_px=10.05, running_vwap=10.05
            ),
            "sh600003": _mk_snapshot(
                "sh600003", "093000", last_px=9.95, open_px=9.95, running_vwap=9.95
            ),
            "sh518880": _mk_snapshot(
                "sh518880",
                "093500",
                last_px=7.55,
                prev_close=7.50,
                open_px=7.52,
                high_px=7.56,
                low_px=7.51,
                running_vwap=7.53,
            ),
        }
    )
    actions1 = {e["symbol"]: e["action"] for e in ev1 if e["kind"] == "EXEC_V5D_ADVISORY"}
    assert actions1["sh600001"] == "BUY_ANTI_GAP_DELAY_ARMED"
    assert actions1["sh600002"] == "BUY_IMMEDIATE_OPEN"
    assert actions1["sh600003"] == "SELL_IMMEDIATE_OPEN"

    # Tick 2: 09:38 sh600001 pulls back below VWAP (-0.5%) -> triggers slice 1 saving +145 bps!
    ev2 = tracker.process_snapshots(
        {
            "sh600001": _mk_snapshot(
                "sh600001", "093800", last_px=10.15, open_px=10.30, running_vwap=10.22
            ),
            "sh518880": _mk_snapshot(
                "sh518880",
                "095000",
                last_px=7.62,
                prev_close=7.50,
                open_px=7.52,
                high_px=7.62,
                low_px=7.51,
                running_vwap=7.55,
            ),
        }
    )
    assert any(e.get("action") == "BUY_PULLBACK_SLICE1_TRIGGERED" for e in ev2)
    assert any(e.get("signal") == "T0_ORB_BREAKOUT_LONG" for e in ev2)

    # Tick 3: 09:55 deadline -> completes slice 2
    ev3 = tracker.process_snapshots(
        {
            "sh600001": _mk_snapshot(
                "sh600001", "095500", last_px=10.18, open_px=10.30, running_vwap=10.20
            ),
        }
    )
    assert any(e.get("action") == "BUY_SLICE2_DEADLINE_COMPLETE" for e in ev3)
    assert (tmp_path / "events.jsonl").is_file()


def test_parse_mkline_into_hf16_and_hf2_factors() -> None:
    raw = []
    px = 10.0
    for i in range(60):
        hh = 9 + (31 + i) // 60
        mm = (31 + i) % 60
        px = px * (1.0 + (0.001 if i % 2 == 0 else -0.0005))
        raw.append(
            [
                f"20261214{hh:02d}{mm:02d}",
                f"{px:.3f}",
                f"{px * 1.001:.3f}",
                f"{px * 1.002:.3f}",
                f"{px * 0.999:.3f}",
                "500.0",
            ]
        )
    bars = parse_tencent_mkline_bars("sh600519", raw)
    assert len(bars) == 60
    hf16 = compute_intraday_microstructure_daily_factors(bars)
    hf2 = compute_hf2_smart_daily_factors(bars)
    assert all(c in hf16.columns for c in HF16_MICROSTRUCTURE_FACTORS)
    assert all(c in hf2.columns for c in HF2_SMART_MICROSTRUCTURE_FACTORS)


def test_intraday_tracker_refuses_live_trading_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE_TRADING_ENABLED must remain false"):
        IntradayLiveTracker()
    assert os.environ.get("LIVE_TRADING_ENABLED") == "true"
