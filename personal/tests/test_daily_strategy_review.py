"""Unit tests for the Daily Post-Close Review & Anti-Overfitting Governance Engine."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from qtrade.config import UnsafeConfiguration
from qtrade.research.daily_strategy_review import (
    SHANGHAI_TZ,
    run_daily_strategy_review,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _seed_clean_workspace(root: Path) -> None:
    # A-share settled account (12 healthy sessions, positive excess alpha)
    curve = []
    nav = 1_000_000.0
    bench = 1_000_000.0
    for i in range(13):
        day = f"2026-12-{i + 1:02d}"
        if i > 0:
            nav *= 1.005 if i != 12 else 0.992
            bench *= 1.000 if i != 12 else 0.995
        curve.append(
            {"session": day, "nav_cny": round(nav, 2), "benchmark_nav_cny": round(bench, 2)}
        )

    _write_json(
        root / "platform/runtime/opt_backtest/paper_accounts/top20_v3_8d_drop2/state.json",
        {
            "account_id": "top20_v3_8d_drop2",
            "track_type": "STOCK_TOP20",
            "status": "ACTIVE_PAPER",
            "reconciliation_status": "CONTINUITY_VERIFIED",
            "last_settled_session": "2026-12-13",
            "completed_sessions": 12,
            "opening_cash_cny": 1_000_000.0,
            "cash_cny": 1000.0,
            "market_value_cny": round(nav - 1000.0, 2),
            "nav_cny": round(nav, 2),
            "daily_pnl_cny": -8000.0,
            "daily_return_pct": -0.80,
            "total_return_pct": round((nav / 1_000_000.0 - 1.0) * 100.0, 2),
            "excess_return_pct": 5.5,
            "max_drawdown_pct": 2.4,
            "current_drawdown_pct": 0.8,
            "total_fees_cny": 1200.0,
            "current_holdings": [
                {"symbol": "sz001259", "unrealized_pnl_pct": 12.5},
                {"symbol": "sh603320", "unrealized_pnl_pct": -1.2},
            ],
            "equity_curve": curve,
        },
    )

    # HK day-1 paper ledger (small -0.41% day-1 dip while HSI fell -0.80%)
    _write_json(
        root / "platform/runtime/hk_live/hk_paper_ledger.json",
        {
            "updated_at_hk": "2026-12-15T16:10:00+08:00",
            "live_trading_enabled": False,
            "strategy": "HK_C6_BlendV2_EMA5_Southbound_Core65_Top8_ETF7500GLD",
            "regime": "BEAR_DEFENSIVE",
            "last_rebalance_date": "2026-12-15",
            "opening_cash_hkd": 1_000_000.0,
            "cash_hkd": 50_000.0,
            "market_value_hkd": 945_900.0,
            "nav_hkd": 995_900.0,
            "total_pnl_hkd": -4_100.0,
            "total_return_pct": -0.41,
            "total_fees_hkd": 980.0,
            "hsi_2800_chg_pct": -0.80,
            "hstech_3033_chg_pct": -0.96,
            "open_positions": [
                {
                    "ticker": "0941.HK",
                    "name": "中国移动",
                    "market_value_hkd": 645_900.0,
                    "unrealized_pnl_hkd": 1200.0,
                    "unrealized_pct": 0.42,
                },
                {
                    "ticker": "7500.HK",
                    "name": "FI二南方恒指-2x",
                    "market_value_hkd": 300_000.0,
                    "unrealized_pnl_hkd": -300.0,
                    "unrealized_pct": -0.10,
                },
            ],
        },
    )

    # US day-1 paper ledger (healthy defensive neutral, tiny -0.11% vs legacy ORB)
    _write_json(
        root / "platform/runtime/us_live/us_paper_ledger.json",
        {
            "updated_at_shanghai": "2026-12-16T00:46:00+08:00",
            "live_trading_enabled": False,
            "strategy": "US_C6_BlendV2_HFStruct3_90_10_EarnShield_HybridHedgeGLD",
            "regime": "BEAR_DEFENSIVE",
            "last_rebalance_date": "2026-12-15",
            "opening_cash_usd": 100_000.0,
            "cash_usd": 98_754.53,
            "market_value_usd": 1_131.51,
            "nav_usd": 99_886.04,
            "total_pnl_usd": -113.96,
            "total_return_pct": -0.114,
            "qqq_chg_pct": 0.22,
            "spy_chg_pct": -0.49,
            "open_positions": [
                {
                    "ticker": "COST",
                    "side": "LONG",
                    "market_value_usd": 20_126.91,
                    "unrealized_pnl_usd": -140.76,
                    "unrealized_pct": -1.93,
                },
                {
                    "ticker": "QQQ",
                    "side": "SHORT_HEDGE",
                    "market_value_usd": -18_995.40,
                    "unrealized_pnl_usd": 425.70,
                    "unrealized_pct": 2.19,
                },
            ],
            "closed_trades": [
                {
                    "reason": "FAILED_ORB_BREAKOUT",
                    "fee_usd": 1.0,
                    "realized_pnl_usd": -277.46,
                }
            ],
        },
    )


def test_single_day_noise_holds_strictly_no_overfit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    _seed_clean_workspace(tmp_path)

    res = run_daily_strategy_review(
        tmp_path,
        session_label="us_close",
        now_shanghai=datetime(2026, 12, 16, 5, 20, tzinfo=SHANGHAI_TZ),
        challengers={"ashare": [], "hk": [], "us": []},
        persist=True,
    )
    report = res["report"]
    assert report["live_trading_enabled"] is False
    assert report["global_verdict"] == "HOLD_NO_CHANGE"
    assert report["parameter_update_required"] is False
    assert report["markets"]["ashare"]["verdict"] == "HOLD_NO_CHANGE"
    assert report["markets"]["hk"]["verdict"] == "HOLD_NO_CHANGE"
    assert report["markets"]["us"]["verdict"] == "HOLD_NO_CHANGE"
    # Active strategy P&L isolates retired ORB (-277.46) from current total (-113.96)
    assert report["markets"]["us"]["active_strategy_pnl_usd"] == pytest.approx(163.50, abs=0.05)

    # Idempotency check: re-running same day does not duplicate history rows
    run_daily_strategy_review(
        tmp_path,
        session_label="us_close",
        now_shanghai=datetime(2026, 12, 16, 5, 25, tzinfo=SHANGHAI_TZ),
        challengers={"ashare": [], "hk": [], "us": []},
        persist=True,
    )
    hist = json.loads((tmp_path / "platform/runtime/reviews/daily_nav_history.json").read_text())
    assert len(hist["hk"]) == 1
    assert len(hist["us"]) == 1


def test_verified_challenger_surfaces_upgrade_ready_without_param_alarm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    _seed_clean_workspace(tmp_path)

    res = run_daily_strategy_review(
        tmp_path,
        session_label="full_day",
        now_shanghai=datetime(2026, 12, 16, 5, 20, tzinfo=SHANGHAI_TZ),
        persist=False,
    )
    report = res["report"]
    assert report["markets"]["us"]["verdict"] == "UPGRADE_CANDIDATE_READY"
    assert report["global_verdict"] == "UPGRADE_CANDIDATE_READY"
    assert report["parameter_update_required"] is False
    assert report["challenger_ready_markets"] == ["us"]


def test_drawdown_warning_and_reconciliation_halt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    _seed_clean_workspace(tmp_path)

    # 1) Breach HK 72% drawdown warning (>= 9.0% DD) -> PARAM_REVIEW
    hk_path = tmp_path / "platform/runtime/hk_live/hk_paper_ledger.json"
    hk = json.loads(hk_path.read_text())
    hk["nav_hkd"] = 900_000.0
    hk["cash_hkd"] = 50_000.0
    hk["open_positions"][0]["market_value_hkd"] = 550_000.0
    hk["open_positions"][1]["market_value_hkd"] = 300_000.0
    hk_path.write_text(json.dumps(hk))

    res_warn = run_daily_strategy_review(
        tmp_path,
        challengers={"ashare": [], "hk": [], "us": []},
        persist=False,
    )
    assert res_warn["report"]["markets"]["hk"]["verdict"] == "PARAM_REVIEW"
    assert res_warn["report"]["parameter_update_required"] is True

    # 2) Trigger A-share reconciliation halt -> RISK_HALT overrides everything
    a_path = tmp_path / "platform/runtime/opt_backtest/paper_accounts/top20_v3_8d_drop2/state.json"
    a_st = json.loads(a_path.read_text())
    a_st["status"] = "HALTED_RECONCILIATION_REQUIRED"
    a_st["reconciliation_status"] = "DRIFT_DETECTED"
    a_path.write_text(json.dumps(a_st))

    res_halt = run_daily_strategy_review(
        tmp_path,
        challengers={"ashare": [], "hk": [], "us": []},
        persist=False,
    )
    assert res_halt["report"]["markets"]["ashare"]["verdict"] == "RISK_HALT"
    assert res_halt["report"]["global_verdict"] == "RISK_HALT"


def test_safety_guard_blocks_live_trading_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(UnsafeConfiguration):
        run_daily_strategy_review(tmp_path, persist=False)
