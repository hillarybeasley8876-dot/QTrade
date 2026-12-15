"""Unit tests for QTrade OOS-Verified Hong Kong Quant Engine (Core65 Top-8 + 7500/2840 ETF)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.research.hk_quant_engine import (
    HK_STOCK_TICKERS,
    HKPaperPortfolioEngine,
    HKQuantConfig,
    compute_hk_core65_etf_overlay_weights,
    compute_hk_strict_t1_snapshot,
    compute_hk_trade_fee_hkd,
)


def _make_hk_synthetic_panel(
    *, hsi_trend: str = "bull", gld_up: bool = True, days: int = 120
) -> pd.DataFrame:
    dates = pd.bdate_range("2026-06-01", periods=days).strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(7)
    rows: list[dict[str, object]] = []

    def _add(tk: str, drift: float, vol: float) -> None:
        px = 50.0
        for i, d in enumerate(dates):
            step = drift
            if tk == "2800.HK":
                if hsi_trend == "bull":
                    step = 0.0014
                elif hsi_trend == "caution":
                    step = 0.0018 if i < days - 12 else -0.0032
                elif hsi_trend == "bear":
                    step = 0.0004 if i < days - 45 else -0.0035
            elif tk == "2840.HK":
                step = 0.0011 if gld_up else -0.0015
            ret = step + float(rng.normal(0.0, vol))
            o = px * (1.0 + float(rng.normal(0.0, vol * 0.2)))
            c = max(2.0, px * (1.0 + ret))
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
                    "volume": 2_000_000.0,
                }
            )
            px = c

    _add("2800.HK", 0.001, 0.011)
    _add("3033.HK", 0.001, 0.016)
    _add("2840.HK", 0.001, 0.007)
    _add("7500.HK", -0.002, 0.022)
    for idx, tk in enumerate(HK_STOCK_TICKERS[:14]):
        _add(tk, 0.0028 - idx * 0.00035, 0.014 + (idx % 3) * 0.004)
    return pd.DataFrame(rows)


def test_hk_stamp_duty_exempt_for_etfs_and_charged_on_stocks() -> None:
    cfg = HKQuantConfig()
    # HK$100,000 stock trade: 0.10% stamp ($100) + 0.025% comm ($25) + 0.01% levy ($10) = HK$135
    stk_fee = compute_hk_trade_fee_hkd("0700.HK", 100_000.0, cfg)
    assert stk_fee == pytest.approx(135.0, abs=0.5)
    # HK$100,000 ETF trade (7500.HK / 2840.HK): ZERO stamp! $25 comm + $5 levy = HK$30
    etf_fee = compute_hk_trade_fee_hkd("7500.HK", 100_000.0, cfg)
    assert etf_fee == pytest.approx(30.0, abs=0.5)
    assert etf_fee < stk_fee * 0.30


def test_hk_three_regime_core65_top8_weights_are_100pct_cash() -> None:
    df_bull = _make_hk_synthetic_panel(hsi_trend="bull", gld_up=True)
    l_b, m_b = compute_hk_strict_t1_snapshot(df_bull)
    p_b = compute_hk_core65_etf_overlay_weights(l_b, m_b)
    assert p_b["regime"] == "BULL_SMOOTH"
    assert len(p_b["selected_leaders"]) == 8
    assert p_b["inv2_7500_weight"] == 0.0
    assert p_b["gld_2840_weight"] == pytest.approx(0.35, abs=1e-4)
    assert sum(p_b["target_weights"].values()) <= 1.0001

    df_bear = _make_hk_synthetic_panel(hsi_trend="bear", gld_up=True)
    l_d, m_d = compute_hk_strict_t1_snapshot(df_bear)
    p_d = compute_hk_core65_etf_overlay_weights(l_d, m_d)
    assert p_d["regime"] == "BEAR_DEFENSIVE"
    assert p_d["inv2_7500_weight"] >= 0.24
    assert p_d["net_hsi_beta_est"] <= 0.18
    assert all(w >= 0.0 for w in p_d["target_weights"].values())
    assert sum(p_d["target_weights"].values()) <= 1.0001


def test_hk_paper_engine_anti_gap_and_cash_accounting(tmp_path: Path) -> None:
    eng = HKPaperPortfolioEngine(
        opening_cash_hkd=1_000_000.0,
        config=HKQuantConfig(anti_gap_buy_threshold=0.012, anti_gap_deadline_hhmm="1015"),
        ledger_path=tmp_path / "hk_ledger.json",
        events_path=tmp_path / "hk_events.jsonl",
    )
    plan = {
        "strategy": "HK_C6_BlendV2_EMA5_Core65_Top8_ETF7500GLD",
        "regime": "BEAR_DEFENSIVE",
        "net_hsi_beta_est": 0.05,
        "target_weights": {
            "0700.HK": 0.30,  # gapped up +2.5% above VWAP -> delay!
            "0941.HK": 0.35,  # flat open -> buy immediately!
            "7500.HK": 0.30,  # stamp-free hedge ETF -> buy immediately!
        },
    }
    q_open = {
        "0700.HK": {
            "last": 400.0,
            "vwap": 392.0,
            "open_gap_pct": 2.5,
            "chg_pct": 2.5,
            "quote_ts": "2026-12-15 09:32:00",
        },
        "0941.HK": {
            "last": 80.0,
            "vwap": 80.0,
            "open_gap_pct": 0.2,
            "chg_pct": 0.2,
            "quote_ts": "2026-12-15 09:32:00",
        },
        "7500.HK": {
            "last": 5.0,
            "vwap": 5.0,
            "open_gap_pct": 0.5,
            "chg_pct": 0.5,
            "quote_ts": "2026-12-15 09:32:00",
        },
    }
    ev1 = eng.step_rebalance(
        plan, q_open, trading_date_hk="2026-12-15", now_hhmm_hk="0932", now_hk="09:32:00"
    )
    assert any(e["action"] == "ANTI_GAP_BUY_DELAY_ARMED" and e["ticker"] == "0700.HK" for e in ev1)
    assert "0700.HK" not in eng.positions
    assert "0941.HK" in eng.positions
    assert "7500.HK" in eng.positions
    assert eng.cash_hkd > 0.0

    # At 09:50 Tencent pulls back to VWAP -> executes delayed fill
    q_pb = dict(q_open)
    q_pb["0700.HK"] = {
        "last": 391.5,
        "vwap": 392.0,
        "open_gap_pct": 2.5,
        "chg_pct": 0.3,
        "quote_ts": "2026-12-15 09:50:00",
    }
    ev2 = eng.step_rebalance(
        plan, q_pb, trading_date_hk="2026-12-15", now_hhmm_hk="0950", now_hk="09:50:00"
    )
    assert any(
        e["reason"] == "ANTI_GAP_VWAP_PULLBACK_FILL" and e["ticker"] == "0700.HK" for e in ev2
    )
    assert "0700.HK" in eng.positions
    eng.persist_ledger(q_pb, plan)
    assert (tmp_path / "hk_ledger.json").is_file()


def test_hk_southbound_outflow_boosts_zero_stamp_7500_hedge_within_cash() -> None:
    df_caut = _make_hk_synthetic_panel(hsi_trend="caution", gld_up=True)
    l_c, m_c = compute_hk_strict_t1_snapshot(df_caut)
    base_plan = compute_hk_core65_etf_overlay_weights(l_c, m_c)

    sb_outflow = {
        "southbound_available": True,
        "southbound_outflow_active": True,
        "southbound_5d_net_buy_m_hkd": -4250.5,
        "southbound_asof_date": m_c["asof_close_date"],
        "southbound_source": "eastmoney_mutual_deal",
    }
    boosted_plan = compute_hk_core65_etf_overlay_weights(l_c, m_c, southbound_state=sb_outflow)
    assert boosted_plan["strategy"] == "HK_C6_BlendV2_EMA5_Southbound_Core65_Top8_ETF7500GLD"
    assert boosted_plan["southbound_outflow_active"] is True
    assert boosted_plan["inv2_7500_weight"] > base_plan["inv2_7500_weight"]
    assert boosted_plan["inv2_7500_weight"] <= HKQuantConfig().southbound_max_inv2_weight + 1e-6
    assert sum(boosted_plan["target_weights"].values()) <= 1.0001
    # Stock selections remain untouched (zero extra HK stock stamp duty!)
    assert boosted_plan["selected_leaders"] == base_plan["selected_leaders"]

    # Positive inflow keeps base 7500.HK weight unchanged
    sb_inflow = dict(
        sb_outflow, southbound_outflow_active=False, southbound_5d_net_buy_m_hkd=8100.0
    )
    inflow_plan = compute_hk_core65_etf_overlay_weights(l_c, m_c, southbound_state=sb_inflow)
    assert inflow_plan["inv2_7500_weight"] == pytest.approx(base_plan["inv2_7500_weight"], abs=1e-4)
    assert inflow_plan["southbound_boost_applied"] == 0.0


def test_hk_engine_refuses_live_trading_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE_TRADING_ENABLED must remain false"):
        HKPaperPortfolioEngine()
