"""Multi-cycle (2020-2026, ~4.65M rows) + external-data enriched Alpha36 training & backtest.

Combines QTrade's 2,759-stock bundle (`20261210.rar`) with external causal datasets:
1. Point-in-time Shenwan industry membership (`stock_industry_clf_hist_sw`, `start_date <= t`)
2. All 31 official Shenwan Level-1 daily industry index OHLCV & turnover series
3. China & US sovereign Treasury yield curves (`bond_zh_us_yield_em`, US yields lagged 1d)
4. 19-ETF cross-asset & style spread series (`512100/510300`, `510880/159915`, `518880`, `511260`)

Evaluates:
- Table A: Exact apples-to-apples 463-session recent OOS window (`2025-01-17 .. 2026-12-10`)
- Table B: Full ~4.3-year multi-cycle OOS window (`2022-09 .. 2026-12-10`, >1,020 sessions)
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from qtrade.research.bundle_loader import load_stitched_bundle_panel
from qtrade.research.daily_market_updater import update_etf_19_panel_incremental
from qtrade.research.external_data_enrichment import sync_external_enrichment_data
from qtrade.research.gcs_object_store import GCSResearchStore
from qtrade.research.strategy_optimization import (
    PortfolioBacktestReport,
    PortfolioOptimizationConfig,
    SignalEngineConfig,
    WalkForwardSignalEngine,
    assert_simulation_safety,
    freeze_next_open_plan,
    run_portfolio_backtest,
)


def _metrics_row(rep: PortfolioBacktestReport, window_label: str) -> dict[str, Any]:
    m = rep.metrics
    return {
        "window": window_label,
        "strategy": rep.strategy_name,
        "total_return_pct": round(m.total_return_net * 100.0, 2),
        "cagr_pct": round(m.cagr_net * 100.0, 2),
        "benchmark_pct": round(m.benchmark_return * 100.0, 2),
        "excess_return_pct": round(m.excess_return_net * 100.0, 2),
        "sharpe": m.sharpe_ratio,
        "sortino": m.sortino_ratio,
        "calmar": m.calmar_ratio,
        "max_drawdown_pct": round(m.max_drawdown * 100.0, 2),
        "turnover_ann": m.turnover_annualized,
        "fees_cny": m.total_fees_cny,
        "trades": m.trade_count,
        "sessions": m.sessions_evaluated,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-root",
        type=Path,
        default=Path("runtime/bundle_20261210/qtrade-data"),
    )
    parser.add_argument("--start-date", default="2020-01-01")
    parser.add_argument("--recent-oos-signal-start", default="2025-01-16")
    parser.add_argument("--output-dir", type=Path, default=Path("platform/runtime/opt_backtest"))
    parser.add_argument("--gcs-bucket", default="")
    parser.add_argument("--gcs-project", default="")
    parser.add_argument("--gcs-prefix", default="qtrade_research")
    parser.add_argument(
        "--gcs-auth", choices=("colab", "adc", "service_account_file"), default="adc"
    )
    parser.add_argument("--gcs-service-account-file", type=Path, default=None)
    args = parser.parse_args()

    assert_simulation_safety()
    t0 = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.gcs_bucket.strip():
        store = GCSResearchStore.create(
            bucket_name=args.gcs_bucket.strip(),
            project_id=args.gcs_project.strip(),
            prefix=args.gcs_prefix,
            auth_mode=args.gcs_auth,
            service_account_path=args.gcs_service_account_file,
            writable=True,
        )
    else:
        store = GCSResearchStore.create_local_mirror(
            mirror_root=args.output_dir / "gcs_mirror",
            bucket_name="qtrade-local-mirror",
            prefix=args.gcs_prefix,
            writable=True,
        )

    print("[1/5] Syncing external PIT Shenwan industries, 31 L1 indices & CN/US yields...")
    etf_df, _ = store.load_live_panel_if_exists("personal_etf_19_daily")
    if etf_df is None or etf_df.empty:
        etf_df, _ = update_etf_19_panel_incremental(store=store, target_end="2026-12-10")

    pit_df, sw_idx_df, yield_df, ext_summary = sync_external_enrichment_data(
        store=store,
        start_date="2017-01-01",
        target_end="2026-12-10",
    )
    print("  External data ready:", ext_summary.to_dict())

    print(
        f"[2/5] Loading expanded multi-cycle 2,759-stock panel from {args.bundle_root} "
        f"(start={args.start_date})..."
    )
    live_2759_df, _ = store.load_live_panel_if_exists("ashare_bundle_2759_daily")
    panel_df, stitch_summary = load_stitched_bundle_panel(
        args.bundle_root,
        start_date=args.start_date,
        universe="shared_mainboard_2759",
        hfq_overlap_policy="quarantine",
        include_benchmark=True,
        etf_510300_bridge_df=etf_df,
        live_extension_df=live_2759_df,
    )
    print(
        f"  Loaded {stitch_summary.symbols_loaded} stocks, {stitch_summary.total_rows:,} rows "
        f"({stitch_summary.start_date} -> {stitch_summary.end_date}) "
        f"in {time.perf_counter()-t0:.1f}s"
    )

    ext_ctx: dict[str, Any] = {
        "pit_industry_df": pit_df,
        "sw_l1_index_df": sw_idx_df,
        "macro_yield_df": yield_df,
        "etf_19_df": etf_df,
    }
    equities = sorted(s for s in panel_df["symbol"].unique() if s != "sh510300")

    print("[3/5] Training multi-cycle Walk-Forward models (2020-2026)...")
    t_sig = time.perf_counter()

    sig_base = SignalEngineConfig(
        feature_set="native9",
        cross_sectional_neutralize=False,
        label_horizon_sessions=1,
        label_mode="close_to_close_1d",
        model_family="lgbm",
        refit_mode="static_initial",
        train_sessions=480,
        validation_sessions=80,
        step_sessions=80,
    )
    sc_base, imp_base = WalkForwardSignalEngine(sig_base).generate_signals(
        panel_df, benchmark_symbol="sh510300", tradable_symbols=equities
    )
    print(f"  - Baseline native9 trained in {time.perf_counter()-t_sig:.1f}s")

    t_s2 = time.perf_counter()
    sig_a24 = SignalEngineConfig(
        feature_set="alpha24_micro",
        cross_sectional_neutralize=True,
        industry_neutralize=False,
        label_horizon_sessions=5,
        label_mode="open_to_open_vol_adjusted",
        model_family="lgbm_ridge_ensemble",
        refit_mode="expanding_walk_forward",
        train_sessions=480,
        validation_sessions=80,
        step_sessions=80,
    )
    sc_a24, imp_a24 = WalkForwardSignalEngine(sig_a24).generate_signals(
        panel_df, benchmark_symbol="sh510300", tradable_symbols=equities
    )
    print(f"  - Multi-cycle Alpha24 trained in {time.perf_counter()-t_s2:.1f}s")

    t_s3 = time.perf_counter()
    sig_a36_h5 = SignalEngineConfig(
        feature_set="alpha36_enriched",
        cross_sectional_neutralize=True,
        industry_neutralize=True,
        label_horizon_sessions=5,
        label_mode="open_to_open_vol_adjusted",
        model_family="lgbm_ridge_ensemble",
        refit_mode="expanding_walk_forward",
        train_sessions=480,
        validation_sessions=80,
        step_sessions=80,
    )
    sc_a36_h5, imp_a36_h5 = WalkForwardSignalEngine(sig_a36_h5).generate_signals(
        panel_df,
        benchmark_symbol="sh510300",
        tradable_symbols=equities,
        external_context=ext_ctx,
    )
    print(
        f"  - Enriched Alpha36 (H5 + PIT Industry/Macro) trained "
        f"in {time.perf_counter()-t_s3:.1f}s"
    )

    t_s4 = time.perf_counter()
    sig_a36_dual = SignalEngineConfig(
        feature_set="alpha36_enriched",
        cross_sectional_neutralize=True,
        industry_neutralize=True,
        label_horizon_sessions=5,
        secondary_horizon_sessions=15,
        secondary_horizon_weight=0.40,
        label_mode="open_to_open_vol_adjusted",
        model_family="lgbm_ridge_ensemble",
        refit_mode="expanding_walk_forward",
        train_sessions=480,
        validation_sessions=80,
        step_sessions=80,
    )
    sc_a36_dual, imp_a36_dual = WalkForwardSignalEngine(sig_a36_dual).generate_signals(
        panel_df,
        benchmark_symbol="sh510300",
        tradable_symbols=equities,
        external_context=ext_ctx,
    )
    print(
        f"  - Enriched Alpha36 Dual-Horizon (H5+H15) trained in {time.perf_counter()-t_s4:.1f}s"
    )

    t_s5 = time.perf_counter()
    sig_a48_multi = SignalEngineConfig(
        feature_set="alpha48_nextgen",
        cross_sectional_neutralize=True,
        industry_neutralize=True,
        label_horizon_sessions=5,
        secondary_horizon_sessions=15,
        secondary_horizon_weight=0.40,
        lgbm_loss="huber",
        recency_halflife_sessions=500.0,
        multi_memory_blend_weight=0.45,
        score_ema_span=5,
        label_mode="open_to_open_vol_adjusted",
        model_family="lgbm_ridge_ensemble",
        refit_mode="expanding_walk_forward",
        train_sessions=480,
        validation_sessions=80,
        step_sessions=80,
    )
    sc_a48_multi, imp_a48_multi = WalkForwardSignalEngine(sig_a48_multi).generate_signals(
        panel_df,
        benchmark_symbol="sh510300",
        tradable_symbols=equities,
        external_context=ext_ctx,
    )
    print(
        f"  - Next-Gen Alpha48 Multi-Ensemble EMA5 trained in {time.perf_counter()-t_s5:.1f}s"
    )

    print(
        "[4/5] Running portfolio simulations on Recent Window (463d) & Full Multi-Cycle (~4.3y)..."
    )
    run_stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    def _port(
        name: str,
        *,
        reb_days: int = 8,
        max_ind: int | None = None,
        max_hold: int = 9999,
        retain_k: int = 25,
    ) -> PortfolioOptimizationConfig:
        return PortfolioOptimizationConfig(
            name=name,
            opening_cash=Decimal("1000000"),
            topk=20,
            retain_topk=retain_k,
            max_drops_per_rebalance=2,
            rebalance_sessions=reb_days,
            min_hold_sessions=5,
            max_hold_sessions=max_hold,
            base_target_exposure=Decimal("0.92") if max_hold > 100 else Decimal("0.80"),
            cost_gate_score_z=0.15 if max_hold > 100 else 0.0,
            anti_chase_daily_return=0.085 if max_hold > 100 else None,
            t1_cash_replenishment=(max_hold > 100),
            prior_confirmed_cash_only=True,
            max_per_industry=max_ind,
        )

    # 1) Recent 463-session window (2025-01-17 -> 2026-12-10) for exact comparison with +25.45%
    recent_ts = pd.Timestamp(args.recent_oos_signal_start)
    recent_specs = [
        (
            "Baseline_MultiCycle_Native9_1d",
            sig_base,
            sc_base.loc[sc_base.index.get_level_values("datetime") >= recent_ts],
            imp_base,
            _port("Baseline_MultiCycle_Native9_1d", reb_days=5, max_hold=20, retain_k=20),
            None,
        ),
        (
            "Expanded2020_Alpha24_5d_Drop2",
            sig_a24,
            sc_a24.loc[sc_a24.index.get_level_values("datetime") >= recent_ts],
            imp_a24,
            _port("Expanded2020_Alpha24_5d_Drop2", reb_days=5),
            None,
        ),
        (
            "Enriched_Alpha36_IndMacro_H5",
            sig_a36_h5,
            sc_a36_h5.loc[sc_a36_h5.index.get_level_values("datetime") >= recent_ts],
            imp_a36_h5,
            _port("Enriched_Alpha36_IndMacro_H5", reb_days=5, max_ind=3),
            pit_df,
        ),
        (
            "Enriched_Alpha36_DualH5H15_5d_IndCap3",
            sig_a36_dual,
            sc_a36_dual.loc[sc_a36_dual.index.get_level_values("datetime") >= recent_ts],
            imp_a36_dual,
            _port("Enriched_Alpha36_DualH5H15_5d_IndCap3", reb_days=5, max_ind=3),
            pit_df,
        ),
        (
            "Enriched_Alpha36_DualH5H15_8d_IndCap3",
            sig_a36_dual,
            sc_a36_dual.loc[sc_a36_dual.index.get_level_values("datetime") >= recent_ts],
            imp_a36_dual,
            _port("Enriched_Alpha36_DualH5H15_8d_IndCap3", reb_days=8, max_ind=3),
            pit_df,
        ),
        (
            "NextGen_Alpha48_MultiEnsemble_EMA5_5d_IndCap3",
            sig_a48_multi,
            sc_a48_multi.loc[sc_a48_multi.index.get_level_values("datetime") >= recent_ts],
            imp_a48_multi,
            _port("NextGen_Alpha48_MultiEnsemble_EMA5_5d_IndCap3", reb_days=5, max_ind=3),
            pit_df,
        ),
    ]

    recent_rows: list[dict[str, Any]] = []
    recent_reports: dict[str, PortfolioBacktestReport] = {}
    for label, s_cfg, s_ser, s_imp, p_cfg, ind_df in recent_specs:
        rep = run_portfolio_backtest(
            market_df=panel_df,
            scores=s_ser,
            portfolio_config=p_cfg,
            signal_config=s_cfg,
            benchmark_symbol="sh510300",
            feature_importances=s_imp,
            pit_industry_df=ind_df,
        )
        recent_reports[label] = rep
        store.save_backtest_report(f"recent463_{label}_{run_stamp}", rep)
        recent_rows.append(_metrics_row(rep, "Recent_463d_2025_2026"))

    # 2) Full Multi-Cycle OOS window (~4.3 years: 2022-09 -> 2026-12-10)
    full_common_ts = max(
        sc_base.index.get_level_values("datetime").min(),
        sc_a24.index.get_level_values("datetime").min(),
        sc_a36_dual.index.get_level_values("datetime").min(),
    )
    full_specs = [
        (
            "FullCycle_Baseline_Native9_1d",
            sig_base,
            sc_base.loc[sc_base.index.get_level_values("datetime") >= full_common_ts],
            imp_base,
            _port("FullCycle_Baseline_Native9_1d", reb_days=5, max_hold=20, retain_k=20),
            None,
        ),
        (
            "FullCycle_Alpha24_5d_Drop2",
            sig_a24,
            sc_a24.loc[sc_a24.index.get_level_values("datetime") >= full_common_ts],
            imp_a24,
            _port("FullCycle_Alpha24_5d_Drop2", reb_days=5),
            None,
        ),
        (
            "FullCycle_Alpha36_DualH5H15_5d_IndCap3",
            sig_a36_dual,
            sc_a36_dual.loc[sc_a36_dual.index.get_level_values("datetime") >= full_common_ts],
            imp_a36_dual,
            _port("FullCycle_Alpha36_DualH5H15_5d_IndCap3", reb_days=5, max_ind=3),
            pit_df,
        ),
        (
            "FullCycle_Alpha36_DualH5H15_8d_IndCap3",
            sig_a36_dual,
            sc_a36_dual.loc[sc_a36_dual.index.get_level_values("datetime") >= full_common_ts],
            imp_a36_dual,
            _port("FullCycle_Alpha36_DualH5H15_8d_IndCap3", reb_days=8, max_ind=3),
            pit_df,
        ),
        (
            "FullCycle_Alpha48_MultiEnsemble_EMA5_5d_IndCap3",
            sig_a48_multi,
            sc_a48_multi.loc[sc_a48_multi.index.get_level_values("datetime") >= full_common_ts],
            imp_a48_multi,
            _port("FullCycle_Alpha48_MultiEnsemble_EMA5_5d_IndCap3", reb_days=5, max_ind=3),
            pit_df,
        ),
    ]

    full_rows: list[dict[str, Any]] = []
    for label, s_cfg, s_ser, s_imp, p_cfg, ind_df in full_specs:
        rep = run_portfolio_backtest(
            market_df=panel_df,
            scores=s_ser,
            portfolio_config=p_cfg,
            signal_config=s_cfg,
            benchmark_symbol="sh510300",
            feature_importances=s_imp,
            pit_industry_df=ind_df,
        )
        store.save_backtest_report(f"fullcycle_{label}_{run_stamp}", rep)
        full_rows.append(_metrics_row(rep, "FullCycle_2022_2026"))

    all_comp_df = pd.DataFrame([*recent_rows, *full_rows])
    comp_csv = args.output_dir / "enriched_alpha36_multicycle_comparison.csv"
    all_comp_df.to_csv(comp_csv, index=False)
    store.save_comparison_suite(
        f"enriched_alpha36_multicycle_{run_stamp}",
        all_comp_df,
        {"external_data": ext_summary.to_dict(), "bundle": stitch_summary.to_dict()},
    )

    print("[5/5] Freezing enriched latest close -> T+1 Next-Open Top-20 execution plan...")
    best_recent_key = "NextGen_Alpha48_MultiEnsemble_EMA5_5d_IndCap3"
    best_scores = sc_a48_multi
    best_imp = imp_a48_multi
    best_port_cfg = _port(best_recent_key, reb_days=5, max_ind=3)
    frozen_plan = freeze_next_open_plan(
        market_df=panel_df[panel_df["date"] >= "2026-11-01"],
        scores=best_scores,
        portfolio_config=best_port_cfg,
        current_holdings={},
        confirmed_cash_cny=Decimal("1000000"),
        is_review_session=True,
        pit_industry_df=pit_df,
    )
    plan_rec = store.save_frozen_plan(
        "top20_2759_alpha36_enriched",
        str(frozen_plan["signal_session"]),
        frozen_plan,
    )

    summary_doc = {
        "external_data_summary": ext_summary.to_dict(),
        "bundle_summary": {
            "start_date": stitch_summary.start_date,
            "end_date": stitch_summary.end_date,
            "symbols_loaded": stitch_summary.symbols_loaded,
            "total_rows": stitch_summary.total_rows,
        },
        "recent_463d_comparison": recent_rows,
        "full_multicycle_comparison": full_rows,
        "best_recent_model": best_recent_key,
        "top18_feature_importances": dict(list(best_imp.items())[:18]),
        "frozen_next_open_plan": {
            "strategy": best_recent_key,
            "signal_session": frozen_plan["signal_session"],
            "plan_uri": plan_rec["latest_uri"],
            "plan_sha256": frozen_plan["plan_sha256"],
            "top10_leaderboard": frozen_plan["top10_leaderboard"],
            "sample_buys": frozen_plan["planned_buys"][:10],
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "live_trading_enabled": False,
    }
    out_json = args.output_dir / "enriched_alpha36_multicycle_summary.json"
    out_json.write_text(
        json.dumps(summary_doc, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== Table A: Recent 463-Session Window (2025-01-17 -> 2026-12-10) ===")
    print(pd.DataFrame(recent_rows).drop(columns=["window"]).to_string(index=False))
    print("\n=== Table B: Full ~4.3-Year Multi-Cycle OOS Window (2022-09 -> 2026-12-10) ===")
    print(pd.DataFrame(full_rows).drop(columns=["window"]).to_string(index=False))
    print(f"\nSaved comparison CSV -> {comp_csv}")
    print(f"Saved summary JSON -> {out_json}")


if __name__ == "__main__":
    main()
