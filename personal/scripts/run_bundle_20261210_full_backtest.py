"""Full 2,759-stock main-board Top-20 (`100w`, `5天一换2只`) evaluation on `20261210.rar`.

Runs end-to-end verification and backtesting on the author's real cross-device bundle:
1. Verifies `public/daily_quality.parquet` and stitches `formal/daily` (<= 2026-11-20)
   with `shared/daily` (2026-11-23 .. 2026-12-10) across all 2,759 main-board A-share stocks,
   enforcing overlap HFQ continuity quarantine and official exchange `score_eligible`,
   `buy_eligible`, `sell_eligible`, `limit_up`, and `limit_down` controls.
2. Evaluates true Top-20 (`topk=20`, ¥1,000,000 capital) arms through QTrade's mandatory
   `TradingService` + `SellabilityLedger` (T+1) pipeline:
   - Arm 0 (`Baseline_2759_Native9_Static1d`): upstream-style `native9` + 1d close label +
     static initial fit + `topk=20, n_drop=2` (`max_hold=20`).
   - Arm 1 (`WalkFwd_2759_Unconstrained`): `Alpha24` + 5d open-to-open vol-adjusted label +
     expanding walk-forward LightGBM+Ridge ensemble, unconstrained turnover.
   - Arm 2 (`Opt_2759_Top20_5d_Drop2`): `Alpha24` + 5d open-to-open vol-adjusted label +
     expanding walk-forward ensemble + `5天一换2只` (`max_drops_per_rebalance=2`, no artificial
     winner eviction) + T+1 cash replenishment.
   - Arm 3 (`Opt_2759_Top20_5d_Drop2_Regime`): Arm 2 + causal downside semi-volatility
     & market-breadth regime budgeting + inverse-vol conviction sizing.
3. Persists the stitched 2,759-stock live panel, comparison suite, and `2026-12-10` post-close
   frozen T+1 next-open Top-20 order plan to `GCSResearchStore` (GCS or local mirror).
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

from qtrade.research.bundle_loader import (
    load_daily_quality_receipts,
    load_stitched_bundle_panel,
)
from qtrade.research.daily_market_updater import update_etf_19_panel_incremental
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-root",
        type=Path,
        default=Path("runtime/bundle_20261210/qtrade-data"),
        help="Path to unpacked qtrade-data directory from 20261210.rar",
    )
    parser.add_argument(
        "--quality-parquet",
        type=Path,
        default=Path("runtime/bundle_20261210/20261210/public/daily_quality.parquet"),
        help="Optional path to public/daily_quality.parquet",
    )
    parser.add_argument("--start-date", default="2023-06-01")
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

    quality_rows: list[dict[str, Any]] = []
    if args.quality_parquet.is_file():
        qdf = load_daily_quality_receipts(args.quality_parquet)
        quality_rows = qdf.to_dict(orient="records")
        print(
            f"[0/4] Loaded public/daily_quality.parquet: {len(qdf)} sessions "
            f"({qdf['session'].iloc[0]} -> {qdf['session'].iloc[-1]}), "
            f"latest stock_raw={qdf['stock_raw'].iloc[-1]}, "
            f"stock_adjusted={qdf['stock_adjusted'].iloc[-1]}"
        )

    etf_df, _ = store.load_live_panel_if_exists("personal_etf_19_daily")
    if etf_df is None or etf_df.empty:
        etf_df, _ = update_etf_19_panel_incremental(store=store, target_end="2026-12-10")

    print(
        f"[1/4] Stitching 2,759 main-board stocks from {args.bundle_root} "
        f"(start={args.start_date})..."
    )
    panel_df, stitch_summary = load_stitched_bundle_panel(
        args.bundle_root,
        start_date=args.start_date,
        universe="shared_mainboard_2759",
        hfq_overlap_policy="quarantine",
        include_benchmark=True,
        etf_510300_bridge_df=etf_df,
    )
    print(
        f"  Stitched {stitch_summary.symbols_loaded} stocks ({stitch_summary.total_rows:,} rows), "
        f"{stitch_summary.start_date} -> {stitch_summary.end_date}; "
        f"2026-12-10 raw_valid={stitch_summary.last_session_raw_valid}, "
        f"adj_valid={stitch_summary.last_session_adj_valid}, "
        f"score_eligible={stitch_summary.last_session_score_eligible}, "
        f"quarantined_hfq={len(stitch_summary.quarantined_hfq_symbols)}"
    )

    live_receipt = store.save_live_panel(
        "ashare_bundle_2759_daily",
        panel_df,
        source_summary=stitch_summary.to_dict(),
    )

    equities = sorted(s for s in panel_df["symbol"].unique() if s != "sh510300")
    print(f"[2/4] Computing Walk-Forward signals across {len(equities)} main-board stocks...")

    base_sig_cfg = SignalEngineConfig(
        feature_set="native9",
        cross_sectional_neutralize=False,
        label_horizon_sessions=1,
        label_mode="close_to_close_1d",
        model_family="lgbm",
        refit_mode="static_initial",
        train_sessions=260,
        validation_sessions=60,
        step_sessions=60,
    )
    base_scores, base_imp = WalkForwardSignalEngine(base_sig_cfg).generate_signals(
        panel_df, benchmark_symbol="sh510300", tradable_symbols=equities
    )

    opt_sig_cfg = SignalEngineConfig(
        feature_set="alpha24_micro",
        cross_sectional_neutralize=True,
        label_horizon_sessions=5,
        label_mode="open_to_open_vol_adjusted",
        model_family="lgbm_ridge_ensemble",
        refit_mode="expanding_walk_forward",
        train_sessions=260,
        validation_sessions=60,
        step_sessions=60,
    )
    opt_scores, opt_imp = WalkForwardSignalEngine(opt_sig_cfg).generate_signals(
        panel_df, benchmark_symbol="sh510300", tradable_symbols=equities
    )

    common_start = max(
        base_scores.index.get_level_values("datetime").min(),
        opt_scores.index.get_level_values("datetime").min(),
    )
    base_scores = base_scores.loc[base_scores.index.get_level_values("datetime") >= common_start]
    opt_scores = opt_scores.loc[opt_scores.index.get_level_values("datetime") >= common_start]

    print("[3/4] Running 1,000,000 CNY Top-20 (`topk=20`) portfolio simulations...")
    arms: list[
        tuple[SignalEngineConfig, pd.Series, dict[str, float], PortfolioOptimizationConfig]
    ] = [
        (
            base_sig_cfg,
            base_scores,
            base_imp,
            PortfolioOptimizationConfig(
                name="Baseline_2759_Native9_Static1d_Drop2",
                opening_cash=Decimal("1000000"),
                topk=20,
                retain_topk=20,
                max_drops_per_rebalance=2,
                rebalance_sessions=5,
                min_hold_sessions=5,
                max_hold_sessions=20,
                base_target_exposure=Decimal("0.80"),
                t1_cash_replenishment=False,
                prior_confirmed_cash_only=True,
            ),
        ),
        (
            opt_sig_cfg,
            opt_scores,
            opt_imp,
            PortfolioOptimizationConfig(
                name="WalkFwd_2759_Alpha24_Unconstrained",
                opening_cash=Decimal("1000000"),
                topk=20,
                retain_topk=20,
                max_drops_per_rebalance=None,
                rebalance_sessions=5,
                min_hold_sessions=5,
                max_hold_sessions=20,
                base_target_exposure=Decimal("0.80"),
                t1_cash_replenishment=True,
                prior_confirmed_cash_only=True,
            ),
        ),
        (
            opt_sig_cfg,
            opt_scores,
            opt_imp,
            PortfolioOptimizationConfig(
                name="Opt_2759_Top20_5d_Drop2_Pure",
                opening_cash=Decimal("1000000"),
                topk=20,
                retain_topk=25,
                max_drops_per_rebalance=2,
                rebalance_sessions=5,
                min_hold_sessions=5,
                max_hold_sessions=9999,
                base_target_exposure=Decimal("0.85"),
                cost_gate_score_z=0.15,
                anti_chase_daily_return=0.085,
                t1_cash_replenishment=True,
                prior_confirmed_cash_only=True,
            ),
        ),
        (
            opt_sig_cfg,
            opt_scores,
            opt_imp,
            PortfolioOptimizationConfig(
                name="Opt_2759_Top20_5d_Drop2_Regime",
                opening_cash=Decimal("1000000"),
                topk=20,
                retain_topk=25,
                max_drops_per_rebalance=2,
                rebalance_sessions=5,
                min_hold_sessions=5,
                max_hold_sessions=9999,
                base_target_exposure=Decimal("0.88"),
                cost_gate_score_z=0.15,
                anti_chase_daily_return=0.085,
                t1_cash_replenishment=True,
                prior_confirmed_cash_only=True,
                regime_mode="vol_targeted_trend",
                target_annual_vol=0.20,
                drawdown_derisk_start=0.12,
                position_sizing="inv_vol_conviction",
            ),
        ),
    ]

    run_stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    reports: list[PortfolioBacktestReport] = []
    rows_summary: list[dict[str, Any]] = []
    for sig_c, sc_s, imp_d, port_c in arms:
        rep = run_portfolio_backtest(
            market_df=panel_df,
            scores=sc_s,
            portfolio_config=port_c,
            signal_config=sig_c,
            benchmark_symbol="sh510300",
            feature_importances=imp_d,
        )
        reports.append(rep)
        store.save_backtest_report(f"{rep.strategy_name}_{run_stamp}", rep)
        m = rep.metrics
        rows_summary.append(
            {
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
        )

    comp_df = pd.DataFrame(rows_summary)
    comp_csv = args.output_dir / "bundle_2759_top20_comparison.csv"
    comp_df.to_csv(comp_csv, index=False)
    suite_id = f"bundle_2759_top20_{stitch_summary.end_date.replace('-', '')}_{run_stamp}"
    store.save_comparison_suite(suite_id, comp_df, stitch_summary.to_dict())

    print("[4/4] Freezing 2026-12-10 post-close -> T+1 Next-Open Top-20 execution plan...")
    best_cfg = arms[-1][3]
    next_open_plan = freeze_next_open_plan(
        market_df=panel_df,
        scores=opt_scores,
        portfolio_config=best_cfg,
        current_holdings={},
        confirmed_cash_cny=Decimal("1000000"),
        is_review_session=True,
    )
    plan_receipt = store.save_frozen_plan(
        "top20_2759_next_open",
        str(next_open_plan["signal_session"]),
        next_open_plan,
    )

    summary_payload = {
        "bundle_stitch_summary": stitch_summary.to_dict(),
        "daily_quality_tail": quality_rows[-3:] if quality_rows else [],
        "live_panel_uri": live_receipt["latest_parquet_uri"],
        "comparison": rows_summary,
        "top15_features": dict(list(opt_imp.items())[:15]),
        "frozen_next_open_plan": {
            "signal_session": next_open_plan["signal_session"],
            "plan_uri": plan_receipt["latest_uri"],
            "plan_sha256": next_open_plan["plan_sha256"],
            "planned_buys_count": len(next_open_plan["planned_buys"]),
            "top10_leaderboard": next_open_plan["top10_leaderboard"],
            "sample_buys": next_open_plan["planned_buys"][:10],
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "live_trading_enabled": False,
    }
    summary_json = args.output_dir / "bundle_2759_full_summary.json"
    summary_json.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== 2,759-Stock Mainboard Top-20 (1,000,000 CNY) Comparison ===")
    print(comp_df.to_string(index=False))
    print(f"\nSaved comparison CSV -> {comp_csv}")
    print(f"Saved full bundle summary JSON -> {summary_json}")


if __name__ == "__main__":
    main()
