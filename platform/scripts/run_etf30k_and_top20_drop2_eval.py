"""Evaluate 30k 19-ETF rotation (vs upstream C02/C03/C07/E06) and 100w Top20 5d-drop2."""

from __future__ import annotations

import argparse
import json
from decimal import Decimal
from pathlib import Path

import pandas as pd

from qtrade.research.etf_30k_strategy import ETFRotationConfig, run_etf_30k_backtest
from qtrade.research.gcs_object_store import GCSResearchStore
from qtrade.research.strategy_optimization import (
    PortfolioOptimizationConfig,
    SignalEngineConfig,
    WalkForwardSignalEngine,
    assert_simulation_safety,
    run_portfolio_backtest,
)
from scripts.run_strategy_optimization_backtest import BENCHMARK_ETF


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("platform/runtime/opt_backtest"))
    args = parser.parse_args()

    assert_simulation_safety()
    store = GCSResearchStore.create_local_mirror(
        mirror_root=args.output_dir / "gcs_mirror",
        bucket_name="qtrade-local-mirror",
        prefix="qtrade_research",
        writable=True,
    )

    etf_df, etf_meta = store.load_live_panel_if_exists("personal_etf_19_daily")
    stock_df, stock_meta = store.load_live_panel_if_exists("ashare_mainboard_daily")
    if etf_df is None or stock_df is None:
        raise RuntimeError("Run update_daily_market_data.py first to populate live panels")

    print("=== PART 1: 30,000 CNY 19-ETF ROTATION BACKTEST (2017-05-02 -> 2026-12-10) ===")
    etf_configs = [
        ETFRotationConfig(
            name="C02_Passive_CSI300_60pct",
            mode="c02_broad60",
            review_sessions=9999,
            slippage_bps=5,
        ),
        ETFRotationConfig(
            name="C03_Upstream_Static4_SL5",
            mode="c03_static4",
            review_sessions=60,
            min_hold_sessions=0,
            slippage_bps=5,
        ),
        ETFRotationConfig(
            name="C07_Upstream_Defensive3_SL5",
            mode="c07_defensive3",
            review_sessions=60,
            min_hold_sessions=0,
            slippage_bps=5,
        ),
        ETFRotationConfig(
            name="E06_Upstream_Active_SL5",
            mode="e06_upstream_active",
            review_sessions=5,
            min_hold_sessions=5,
            slippage_bps=5,
        ),
        ETFRotationConfig(
            name="Opt1_Safe_CrossAsset_SL5",
            mode="opt_safe_cross_asset_vol_target",
            review_sessions=10,
            min_hold_sessions=5,
            min_resize_cny=Decimal("3000"),
            slippage_bps=5,
            max_equity_sleeve=0.28,
        ),
        ETFRotationConfig(
            name="Opt1_Safe_CrossAsset_SL10",
            mode="opt_safe_cross_asset_vol_target",
            review_sessions=10,
            min_hold_sessions=5,
            min_resize_cny=Decimal("3000"),
            slippage_bps=10,
            max_equity_sleeve=0.28,
        ),
        ETFRotationConfig(
            name="Opt1_Safe_CrossAsset_SL15",
            mode="opt_safe_cross_asset_vol_target",
            review_sessions=10,
            min_hold_sessions=5,
            min_resize_cny=Decimal("3000"),
            slippage_bps=15,
            max_equity_sleeve=0.28,
        ),
        ETFRotationConfig(
            name="Opt2_Growth_CrossAsset_SL5",
            mode="opt_growth_cross_asset_ml",
            review_sessions=15,
            min_hold_sessions=10,
            min_resize_cny=Decimal("3000"),
            slippage_bps=5,
            max_gross_budget=0.92,
            max_equity_sleeve=0.62,
        ),
    ]
    etf_rows = []
    for cfg in etf_configs:
        rep = run_etf_30k_backtest(etf_df, cfg, eval_start_date="2017-05-02")
        m = rep.metrics
        nav_end = round(30000.0 * (1.0 + m.total_return_net), 2)
        etf_rows.append(
            {
                "strategy": cfg.name,
                "slip_bp": cfg.slippage_bps,
                "end_nav_cny": nav_end,
                "net_profit_cny": round(nav_end - 30000.0, 2),
                "total_ret_pct": round(m.total_return_net * 100, 2),
                "cagr_pct": round(m.cagr_net * 100, 2),
                "max_dd_pct": round(m.max_drawdown * 100, 2),
                "dd_under_10pct": m.max_drawdown <= 0.10,
                "sharpe": m.sharpe_ratio,
                "calmar": m.calmar_ratio,
                "fees_cny": m.total_fees_cny,
                "trades": m.trade_count,
                "avg_exp_pct": round(m.avg_equity_exposure * 100, 1),
            }
        )
    etf_table = pd.DataFrame(etf_rows)
    print(etf_table.to_string(index=False))

    print("\n=== PART 2: 1,000,000 CNY TOP-20 STOCK '5-DAY SWAP MAX 2' BACKTEST ===")
    equities = sorted(s for s in stock_df["symbol"].unique() if s not in {"sh510300", "sh511010"})
    sig_base = SignalEngineConfig(
        feature_set="native9",
        cross_sectional_neutralize=False,
        label_horizon_sessions=1,
        label_mode="close_to_close_1d",
        model_family="lgbm",
        refit_mode="static_initial",
        train_sessions=360,
        validation_sessions=80,
        step_sessions=60,
    )
    sig_opt = SignalEngineConfig(
        feature_set="alpha24_micro",
        cross_sectional_neutralize=True,
        label_horizon_sessions=5,
        label_mode="open_to_open_vol_adjusted",
        model_family="lgbm_ridge_ensemble",
        refit_mode="expanding_walk_forward",
        train_sessions=360,
        validation_sessions=80,
        step_sessions=60,
    )
    sc_base, _ = WalkForwardSignalEngine(sig_base).generate_signals(
        stock_df, benchmark_symbol=BENCHMARK_ETF, tradable_symbols=equities
    )
    sc_opt, imp_opt = WalkForwardSignalEngine(sig_opt).generate_signals(
        stock_df, benchmark_symbol=BENCHMARK_ETF, tradable_symbols=equities
    )
    c_start = max(
        sc_base.index.get_level_values("datetime").min(),
        sc_opt.index.get_level_values("datetime").min(),
    )
    sc_base = sc_base.loc[sc_base.index.get_level_values("datetime") >= c_start]
    sc_opt = sc_opt.loc[sc_opt.index.get_level_values("datetime") >= c_start]

    k_top = min(20, max(12, len(equities) // 4))
    top20_arms = [
        (
            "TopK_Baseline_1dLGBM_5d_Drop2",
            sc_base,
            sig_base,
            PortfolioOptimizationConfig(
                name="TopK_Baseline_1dLGBM_5d_Drop2",
                opening_cash=Decimal("1000000"),
                topk=k_top,
                retain_topk=k_top,
                max_drops_per_rebalance=2,
                rebalance_sessions=5,
                min_hold_sessions=5,
                max_hold_sessions=9999,
                base_target_exposure=Decimal("0.80"),
            ),
        ),
        (
            "TopK_Opt_Alpha24_5d_Unconstrained",
            sc_opt,
            sig_opt,
            PortfolioOptimizationConfig(
                name="TopK_Opt_Alpha24_5d_Unconstrained",
                opening_cash=Decimal("1000000"),
                topk=k_top,
                retain_topk=k_top,
                max_drops_per_rebalance=None,
                rebalance_sessions=5,
                min_hold_sessions=5,
                max_hold_sessions=9999,
                base_target_exposure=Decimal("0.80"),
            ),
        ),
        (
            "TopK_Opt_Alpha24_5d_Drop2",
            sc_opt,
            sig_opt,
            PortfolioOptimizationConfig(
                name="TopK_Opt_Alpha24_5d_Drop2",
                opening_cash=Decimal("1000000"),
                topk=k_top,
                retain_topk=k_top,
                max_drops_per_rebalance=2,
                rebalance_sessions=5,
                min_hold_sessions=5,
                max_hold_sessions=9999,
                base_target_exposure=Decimal("0.80"),
            ),
        ),
        (
            "TopK_Opt_Alpha24_5d_Drop3",
            sc_opt,
            sig_opt,
            PortfolioOptimizationConfig(
                name="TopK_Opt_Alpha24_5d_Drop3",
                opening_cash=Decimal("1000000"),
                topk=k_top,
                retain_topk=k_top,
                max_drops_per_rebalance=3,
                rebalance_sessions=5,
                min_hold_sessions=5,
                max_hold_sessions=9999,
                base_target_exposure=Decimal("0.80"),
            ),
        ),
    ]
    top20_rows = []
    for name, sc_s, s_cfg, p_cfg in top20_arms:
        rep = run_portfolio_backtest(
            market_df=stock_df,
            scores=sc_s,
            portfolio_config=p_cfg,
            signal_config=s_cfg,
            benchmark_symbol=BENCHMARK_ETF,
            feature_importances=imp_opt,
        )
        m = rep.metrics
        top20_rows.append(
            {
                "strategy": name,
                "topk": p_cfg.topk,
                "n_drop": p_cfg.max_drops_per_rebalance or "ALL",
                "total_ret_pct": round(m.total_return_net * 100, 2),
                "cagr_pct": round(m.cagr_net * 100, 2),
                "bench_pct": round(m.benchmark_return * 100, 2),
                "excess_pct": round(m.excess_return_net * 100, 2),
                "sharpe": m.sharpe_ratio,
                "calmar": m.calmar_ratio,
                "max_dd_pct": round(m.max_drawdown * 100, 2),
                "turnover_ann": m.turnover_annualized,
                "fees_cny": m.total_fees_cny,
                "trades": m.trade_count,
            }
        )
    top20_table = pd.DataFrame(top20_rows)
    print(top20_table.to_string(index=False))

    etf_table.to_csv(args.output_dir / "etf_30k_19universe_comparison.csv", index=False)
    top20_table.to_csv(args.output_dir / "top20_100w_5d_drop2_comparison.csv", index=False)
    (args.output_dir / "targeted_solutions_summary.json").write_text(
        json.dumps(
            {
                "etf_meta": etf_meta,
                "stock_meta": stock_meta,
                "etf_30k_results": etf_rows,
                "top20_100w_results": top20_rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
