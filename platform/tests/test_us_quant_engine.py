"""Unit tests for QTrade OOS-Verified US Nasdaq Quant Engine (C6_BlendV2_EMA3 + HybridHedgeGLD)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.research.us_quant_engine import (
    TRADEABLE_TICKERS,
    USPaperPortfolioEngine,
    USQuantConfig,
    compute_hf_struct3_from_intraday_bars,
    compute_hybrid_hedge_gld_weights,
    compute_strict_t1_factor_snapshot,
)


def _make_synthetic_daily_panel(
    *, qqq_trend: str = "bull", gld_up: bool = True, days: int = 120
) -> pd.DataFrame:
    dates = pd.bdate_range("2026-06-01", periods=days).strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []

    def _add(tk: str, drift: float, vol: float) -> None:
        px = 100.0
        for i, d in enumerate(dates):
            step = drift
            if tk == "QQQ":
                if qqq_trend == "bull":
                    step = 0.0012
                elif qqq_trend == "caution":
                    step = 0.0018 if i < days - 12 else -0.0030
                elif qqq_trend == "bear":
                    step = 0.0005 if i < days - 45 else -0.0035
            elif tk == "GLD":
                step = 0.0010 if gld_up else -0.0015
            ret = step + float(rng.normal(0.0, vol))
            o = px * (1.0 + float(rng.normal(0.0, vol * 0.25)))
            c = max(5.0, px * (1.0 + ret))
            h = max(o, c) * (1.0 + abs(float(rng.normal(0.0, vol * 0.3))))
            lo = min(o, c) * (1.0 - abs(float(rng.normal(0.0, vol * 0.3))))
            rows.append(
                {
                    "ticker": tk,
                    "date": d,
                    "open": o,
                    "high": h,
                    "low": lo,
                    "close": c,
                    "volume": 1_000_000.0,
                }
            )
            px = c

    _add("SPY", 0.0008, 0.008)
    _add("QQQ", 0.0010, 0.010)
    _add("GLD", 0.0008, 0.006)
    _add("TLT", 0.0001, 0.007)
    for idx, tk in enumerate(TRADEABLE_TICKERS[:12]):
        drift = 0.0030 - idx * 0.00045
        vol = 0.012 + (idx % 3) * 0.005
        _add(tk, drift, vol)
    return pd.DataFrame(rows)


def test_c6_blend_v2_scores_and_three_regime_allocations() -> None:
    # 1. Bull smooth: no short QQQ hedge, high equity allocation
    df_bull = _make_synthetic_daily_panel(qqq_trend="bull", gld_up=True)
    latest_b, macro_b = compute_strict_t1_factor_snapshot(df_bull)
    assert len(latest_b) == 12
    assert "c6_score" in latest_b.columns
    plan_b = compute_hybrid_hedge_gld_weights(latest_b, macro_b)
    assert plan_b["regime"] == "BULL_SMOOTH"
    assert plan_b["short_qqq_hedge_weight"] == 0.0
    assert len(plan_b["selected_leaders"]) == 6
    assert "QQQ" not in plan_b["target_weights"]

    # 2. Caution pullback: adds partial short QQQ hedge + GLD safe haven
    df_caut = _make_synthetic_daily_panel(qqq_trend="caution", gld_up=True)
    latest_c, macro_c = compute_strict_t1_factor_snapshot(df_caut)
    plan_c = compute_hybrid_hedge_gld_weights(latest_c, macro_c)
    assert plan_c["regime"] in {"CAUTION_PULLBACK", "BEAR_DEFENSIVE"}
    assert plan_c["short_qqq_hedge_weight"] > 0.0
    assert plan_c["target_weights"]["QQQ"] < 0.0
    assert plan_c["target_weights"]["GLD"] > 0.0

    # 3. Bear defensive: ~market-neutral leaders vs short QQQ + 45% GLD
    df_bear = _make_synthetic_daily_panel(qqq_trend="bear", gld_up=True)
    latest_d, macro_d = compute_strict_t1_factor_snapshot(df_bear)
    plan_d = compute_hybrid_hedge_gld_weights(latest_d, macro_d)
    assert plan_d["regime"] == "BEAR_DEFENSIVE"
    assert plan_d["short_qqq_hedge_weight"] >= 0.35 * plan_d["vol_scale"] - 1e-4
    assert plan_d["gld_safe_haven_weight"] == pytest.approx(0.45, abs=1e-4)


def test_long_short_paper_accounting_and_anti_gap_vwap_state_machine(tmp_path: Path) -> None:
    engine = USPaperPortfolioEngine(
        opening_cash_usd=100_000.0,
        config=USQuantConfig(
            slippage_bps=0.0,
            commission_per_share_usd=0.0,
            min_commission_usd=0.0,
            anti_gap_buy_threshold=0.012,
            anti_gap_deadline_hhmm="1030",
        ),
        ledger_path=tmp_path / "ledger.json",
        events_path=tmp_path / "events.jsonl",
    )
    plan = {
        "strategy": "US_C6_BlendV2_EMA3_HybridHedgeGLD",
        "regime": "CAUTION_PULLBACK",
        "net_equity_exposure": 0.40,
        "target_weights": {
            "NVDA": 0.40,  # gapped up +2.5% above VWAP -> must delay!
            "AVGO": 0.35,  # normal gap -> immediate buy!
            "QQQ": -0.35,  # short beta hedge -> immediate short!
            "GLD": 0.30,  # safe haven -> immediate buy!
        },
    }
    quotes_open = {
        "NVDA": {
            "last": 100.0,
            "vwap": 98.5,
            "open_gap_pct": 2.5,
            "chg_pct": 2.5,
            "quote_ts": "2026-12-14 09:35:00",
        },
        "AVGO": {
            "last": 200.0,
            "vwap": 199.8,
            "open_gap_pct": 0.4,
            "chg_pct": 0.4,
            "quote_ts": "2026-12-14 09:35:00",
        },
        "QQQ": {
            "last": 500.0,
            "vwap": 500.0,
            "open_gap_pct": -0.2,
            "chg_pct": -0.2,
            "quote_ts": "2026-12-14 09:35:00",
        },
        "GLD": {
            "last": 250.0,
            "vwap": 250.0,
            "open_gap_pct": 0.3,
            "chg_pct": 0.3,
            "quote_ts": "2026-12-14 09:35:00",
        },
    }

    ev1 = engine.step_rebalance(
        plan, quotes_open, trading_date_ny="2026-12-14", now_hhmm_ny="0935", now_sh="22:35:00"
    )
    assert any(e["action"] == "ANTI_GAP_BUY_DELAY_ARMED" and e["ticker"] == "NVDA" for e in ev1)
    assert "NVDA" not in engine.positions
    assert engine.positions["AVGO"]["shares"] == 175
    assert engine.positions["QQQ"]["shares"] == -70  # Short 70 shares of QQQ!
    assert engine.positions["GLD"]["shares"] == 120

    # Zero-slippage instant NAV check after opening both LONG and SHORT legs
    nav1, _, _ = engine.mark_to_market_nav(quotes_open)
    assert nav1 == pytest.approx(100_000.0, abs=1e-6)

    # Market drops: QQQ -2% ($490 -> +$700 short profit!), NVDA hits VWAP $98.0 -> delayed fill!
    quotes_pullback = {
        "NVDA": {
            "last": 98.0,
            "vwap": 98.5,
            "open_gap_pct": 2.5,
            "chg_pct": 0.5,
            "quote_ts": "2026-12-14 09:50:00",
        },
        "AVGO": {
            "last": 200.0,
            "vwap": 200.0,
            "open_gap_pct": 0.4,
            "chg_pct": 0.4,
            "quote_ts": "2026-12-14 09:50:00",
        },
        "QQQ": {
            "last": 490.0,
            "vwap": 495.0,
            "open_gap_pct": -0.2,
            "chg_pct": -2.2,
            "quote_ts": "2026-12-14 09:50:00",
        },
        "GLD": {
            "last": 252.0,
            "vwap": 251.0,
            "open_gap_pct": 0.3,
            "chg_pct": 1.1,
            "quote_ts": "2026-12-14 09:50:00",
        },
    }
    ev2 = engine.step_rebalance(
        plan, quotes_pullback, trading_date_ny="2026-12-14", now_hhmm_ny="0950", now_sh="22:50:00"
    )
    assert any(e["reason"] == "ANTI_GAP_VWAP_PULLBACK_FILL" and e["ticker"] == "NVDA" for e in ev2)
    assert "NVDA" in engine.positions
    nav2, _, _ = engine.mark_to_market_nav(quotes_pullback)
    # Short QQQ gained +70 * $10 = +$700; Long GLD gained +120 * $2 = +$240 => NAV = $100,940!
    assert nav2 == pytest.approx(100_940.0, abs=1e-4)

    # Persist & reload ledger cleanly preserving both long and short positions
    engine.persist_ledger(quotes_pullback, plan)
    engine2 = USPaperPortfolioEngine(ledger_path=tmp_path / "ledger.json")
    assert engine2.load_existing_ledger() is True
    assert engine2.positions["QQQ"]["shares"] == -70
    nav_reload, _, _ = engine2.mark_to_market_nav(quotes_pullback)
    assert nav_reload == pytest.approx(nav2, abs=1e-2)


def test_hf_struct3_90_10_overlay_and_clean_fallback() -> None:
    df_bull = _make_synthetic_daily_panel(qqq_trend="bull", gld_up=True)
    dates = sorted(df_bull["date"].unique())[-15:]
    # Build synthetic intraday 5m bars for all 12 tradeable tickers over 15 sessions
    bar_rows: list[dict[str, object]] = []
    for idx, tk in enumerate(TRADEABLE_TICKERS[:12]):
        for d in dates:
            px = 100.0
            for b in range(78):
                hh = 9 + (30 + b * 5) // 60
                mm = (30 + b * 5) % 60
                step = 0.0010 if (idx % 2 == 0 and b < 36) else -0.0004
                nxt = px * (1.0 + step)
                bar_rows.append(
                    {
                        "ticker": tk,
                        "date": d,
                        "hhmm": f"{hh:02d}{mm:02d}",
                        "open": px,
                        "high": max(px, nxt) * 1.001,
                        "low": min(px, nxt) * 0.999,
                        "close": nxt,
                        "volume": 20_000.0 + idx * 1000.0,
                    }
                )
                px = nxt

    hf_daily = compute_hf_struct3_from_intraday_bars(pd.DataFrame(bar_rows))
    assert len(hf_daily) == 12 * 15
    assert {"hf_upside_rv_ratio", "hf2_open_to_vwap", "hf2_pm_minus_am_ret"}.issubset(
        set(hf_daily.columns)
    )

    latest_hf, macro_hf = compute_strict_t1_factor_snapshot(
        df_bull, hf_daily_df=hf_daily, hf_weight=0.10, hf_source="synthetic_5m"
    )
    assert macro_hf["hf_struct3_active"] is True
    assert macro_hf["hf_struct3_weight"] == pytest.approx(0.10)
    assert macro_hf["hf_struct3_source"] == "synthetic_5m"
    plan_hf = compute_hybrid_hedge_gld_weights(latest_hf, macro_hf)
    assert plan_hf["strategy"] == "US_C6_BlendV2_HFStruct3_90_10_HybridHedgeGLD"

    # Graceful fallback when HF data is empty
    latest_fb, macro_fb = compute_strict_t1_factor_snapshot(df_bull, hf_daily_df=pd.DataFrame())
    assert macro_fb["hf_struct3_active"] is False
    plan_fb = compute_hybrid_hedge_gld_weights(latest_fb, macro_fb)
    assert plan_fb["strategy"] == "US_C6_BlendV2_EMA3_HybridHedgeGLD"


def test_us_earnings_shield_zeros_blackout_leader_and_scales_qqq_hedge() -> None:
    df_bear = _make_synthetic_daily_panel(qqq_trend="bear", gld_up=True)
    latest, macro = compute_strict_t1_factor_snapshot(df_bear)
    base_plan = compute_hybrid_hedge_gld_weights(latest, macro)
    target_tk = base_plan["selected_leaders"][0]
    assert target_tk in base_plan["target_weights"]

    shield_plan = compute_hybrid_hedge_gld_weights(
        latest,
        macro,
        earnings_blackout_tickers={target_tk},
        earnings_shield_source="nasdaq_earnings_calendar",
    )
    assert shield_plan["strategy"] == "US_C6_BlendV2_EMA3_EarnShield_HybridHedgeGLD"
    assert shield_plan["earnings_shielded_tickers"] == [target_tk]
    assert target_tk not in shield_plan["target_weights"]
    # Leader list stays intact so hysteresis doesn't wrongly churn after earnings passes
    assert shield_plan["selected_leaders"] == base_plan["selected_leaders"]
    # Short QQQ hedge scales down proportionally to active equity weight
    assert shield_plan["gross_long_equity_weight"] < base_plan["gross_long_equity_weight"]
    assert shield_plan["short_qqq_hedge_weight"] < base_plan["short_qqq_hedge_weight"]


def test_us_quant_engine_refuses_live_trading_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE_TRADING_ENABLED must remain false"):
        USPaperPortfolioEngine()
