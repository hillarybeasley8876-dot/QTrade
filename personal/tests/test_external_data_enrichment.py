"""Unit tests for external point-in-time data enrichment, Alpha36, and sector caps."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.research.external_data_enrichment import (
    build_causal_macro_style_table,
    build_pit_industry_matrix,
    build_sw_l1_official_features,
)
from qtrade.research.strategy_optimization import (
    ALPHA36_FACTORS,
    PortfolioOptimizationConfig,
    SignalEngineConfig,
    WalkForwardSignalEngine,
    compute_factor_panel,
    run_portfolio_backtest,
)


def _synthetic_market_and_external() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    rng = np.random.default_rng(20261211)
    dates = pd.bdate_range("2024-01-02", periods=190)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    symbols = [
        "sh600000",
        "sh600036",
        "sh601398",
        "sh600519",
        "sz000858",
        "sz000333",
        "sh601899",
        "sz002594",
        "sh510300",
    ]
    rows = []
    for s_idx, sym in enumerate(symbols):
        px = 15.0 + s_idx * 3.0
        drift = 0.0006 * ((s_idx % 4) - 1.2)
        for d_str in date_strs:
            ret = drift + rng.normal(0.0, 0.015)
            px = max(2.0, px * (1.0 + ret))
            ro = round(px * (1.0 + rng.normal(0.0, 0.003)), 2)
            rc = round(px, 2)
            rh = round(max(ro, rc) * 1.01, 2)
            rl = round(min(ro, rc) * 0.99, 2)
            vol = float(int(800_000 + rng.uniform(0, 400_000)))
            rows.append(
                {
                    "date": d_str,
                    "symbol": sym,
                    "raw_open": ro,
                    "raw_high": rh,
                    "raw_low": rl,
                    "raw_close": rc,
                    "hfq_open": ro * 2.0,
                    "hfq_high": rh * 2.0,
                    "hfq_low": rl * 2.0,
                    "hfq_close": rc * 2.0,
                    "volume": vol,
                    "amount": vol * rc,
                    "score_eligible": sym != "sh510300",
                    "buy_eligible": True,
                    "sell_eligible": True,
                    "train_eligible": sym != "sh510300",
                }
            )
    market_df = pd.DataFrame(rows)

    # Point-in-time industry table including a mid-sample reclassification on sh601899
    pit_records = [
        ("600000", "2010-01-01", "48", "801780"),
        ("600036", "2010-01-01", "48", "801780"),
        ("601398", "2010-01-01", "48", "801780"),
        ("600519", "2010-01-01", "34", "801120"),
        ("000858", "2010-01-01", "34", "801120"),
        ("000333", "2010-01-01", "33", "801110"),
        ("601899", "2015-01-01", "24", "801050"),
        ("601899", date_strs[120], "74", "801950"),
        ("002594", "2015-01-01", "28", "801880"),
    ]
    pit_df = pd.DataFrame(
        pit_records,
        columns=["code6", "start_date", "sw_l1_prefix", "sw_l1_index_code"],
    )

    sw_rows = []
    for idx_code in ("801780", "801120", "801110", "801050", "801950", "801880"):
        lvl = 1000.0
        for d_str in date_strs:
            lvl *= 1.0 + rng.normal(0.0003, 0.012)
            sw_rows.append(
                {
                    "date": d_str,
                    "symbol": f"sw_{idx_code}",
                    "sw_l1_index_code": idx_code,
                    "close": round(lvl, 2),
                    "amount": 5e9,
                }
            )
    sw_idx_df = pd.DataFrame(sw_rows)

    yield_df = pd.DataFrame(
        {
            "date": date_strs,
            "cn_10y": np.linspace(2.4, 1.8, len(date_strs)),
            "cn_10y_2y": np.linspace(0.35, 0.45, len(date_strs)),
            "us_10y_lag1": np.linspace(4.1, 4.5, len(date_strs)),
            "cn_us_10y_spread": np.linspace(-1.7, -2.7, len(date_strs)),
        }
    )

    etf_rows = []
    for esym, drift in [
        ("sh510300", 0.0002),
        ("sh512100", 0.0005),
        ("sh510880", 0.0004),
        ("sz159915", 0.0001),
        ("sz159920", 0.0003),
        ("sh518880", 0.0004),
        ("sh511260", 0.0002),
    ]:
        epx = 3.0
        for d_str in date_strs:
            epx *= 1.0 + drift
            etf_rows.append({"date": d_str, "symbol": esym, "hfq_close": epx})
    etf_df = pd.DataFrame(etf_rows)
    return market_df, pit_df, sw_idx_df, yield_df, etf_df


def test_pit_industry_matrix_strictly_prevents_reclassification_lookahead() -> None:
    market_df, pit_df, sw_idx_df, yield_df, etf_df = _synthetic_market_and_external()
    dts = pd.DatetimeIndex(sorted(pd.to_datetime(market_df["date"].unique())))
    syms = pd.Index(["sh601899", "sh600000", "sz999999"])

    pit_mat = build_pit_industry_matrix(dts, syms, pit_df)
    # Before index 120, sh601899 must remain '24'; from index 120 onward it becomes '74'
    assert pit_mat.iloc[119]["sh601899"] == "24"
    assert pit_mat.iloc[120]["sh601899"] == "74"
    assert pit_mat.iloc[50]["sz999999"] == "UNASSIGNED"

    sw_feats = build_sw_l1_official_features(dts, pit_df, sw_idx_df)
    assert "48" in sw_feats["ret20"].columns
    macro_tbl = build_causal_macro_style_table(dts, yield_df=yield_df, etf_19_df=etf_df)
    assert set(macro_tbl.columns) >= {
        "cn_10y_chg20_bp",
        "small_vs_large_20",
        "div_vs_growth_20",
    }


def test_alpha36_dual_horizon_and_max_per_industry_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    market_df, pit_df, sw_idx_df, yield_df, etf_df = _synthetic_market_and_external()
    ext_ctx = {
        "pit_industry_df": pit_df,
        "sw_l1_index_df": sw_idx_df,
        "macro_yield_df": yield_df,
        "etf_19_df": etf_df,
    }

    f_panel = compute_factor_panel(
        market_df,
        benchmark_symbol="sh510300",
        feature_set="alpha36_enriched",
        external_context=ext_ctx,
    )
    assert tuple(f_panel.columns) == ALPHA36_FACTORS

    equities = [s for s in sorted(market_df["symbol"].unique()) if s != "sh510300"]
    sig_cfg = SignalEngineConfig(
        feature_set="alpha36_enriched",
        cross_sectional_neutralize=True,
        industry_neutralize=True,
        label_horizon_sessions=5,
        secondary_horizon_sessions=10,
        secondary_horizon_weight=0.35,
        model_family="ridge",
        refit_mode="expanding_walk_forward",
        train_sessions=60,
        validation_sessions=25,
        step_sessions=25,
    )
    scores, imp = WalkForwardSignalEngine(sig_cfg).generate_signals(
        market_df,
        benchmark_symbol="sh510300",
        tradable_symbols=equities,
        external_context=ext_ctx,
    )
    assert not scores.empty
    assert len(imp) == 36

    # Enforce max_per_industry=1: although 3 bank stocks ('48') exist, at most 1 may be bought!
    port_cfg = PortfolioOptimizationConfig(
        name="Test_Alpha36_IndCap1",
        opening_cash=Decimal("500000"),
        topk=4,
        retain_topk=4,
        max_drops_per_rebalance=2,
        rebalance_sessions=5,
        min_hold_sessions=5,
        max_hold_sessions=999,
        max_per_industry=1,
    )
    rep = run_portfolio_backtest(
        market_df=market_df,
        scores=scores,
        portfolio_config=port_cfg,
        signal_config=sig_cfg,
        benchmark_symbol="sh510300",
        feature_importances=imp,
        pit_industry_df=pit_df,
    )
    assert rep.metrics.sessions_evaluated > 0
    first_day = rep.trades[0]["date"]
    first_day_buys = [
        t["symbol"] for t in rep.trades if t["date"] == first_day and t["side"] == "BUY"
    ]
    banks_bought = set(first_day_buys) & {"sh600000", "sh600036", "sh601398"}
    assert len(banks_bought) <= 1
