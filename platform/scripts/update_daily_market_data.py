"""One-command daily stock & 19-ETF incremental market updater + T+1 frozen order planner.

Solves QTrade's daily data collection & next-open target generation workflow:
  1. Incrementally updates the 19-ETF panel (`personal_etf_19_daily`) and A-share stock
     panel (`ashare_mainboard_daily`) up to the latest closed Shanghai session.
  2. Persists SHA-256 verified Parquet & manifests to Google Cloud Storage (or local mirror).
  3. Freezes next-session open order plans for:
     - Top20 (1,000,000 CNY, Alpha48 Multi-Memory EMA5, 5-day review, max 2 drops, Shenwan L1 cap 3)
     - Personal 30,000 CNY 19-ETF Cross-Asset Rotation (Sortino+FastStop Growth & <10% DD Safe)
"""

from __future__ import annotations

import argparse
import json
from decimal import Decimal
from pathlib import Path

import pandas as pd

from qtrade.research.daily_market_updater import (
    effective_closed_date,
    sync_bundle_mainboard_to_store,
    update_etf_19_panel_incremental,
    update_stock_panel_incremental,
)
from qtrade.research.etf_30k_strategy import (
    ETF_CATEGORY_MAP,
    ETFRotationConfig,
    _compute_etf_features,
    compute_etf_target_weights,
)
from qtrade.research.external_data_enrichment import sync_external_enrichment_data
from qtrade.research.gcs_object_store import GCSResearchStore
from qtrade.research.strategy_optimization import (
    PortfolioOptimizationConfig,
    SignalEngineConfig,
    WalkForwardSignalEngine,
    assert_simulation_safety,
    blend_cross_architecture_scores,
    freeze_next_open_plan,
)
from scripts.run_strategy_optimization_backtest import BENCHMARK_ETF, DEFAULT_MAINBOARD_POOL


def build_etf_30k_next_open_plan(
    etf_df: pd.DataFrame,
    cfg: ETFRotationConfig,
    *,
    macro_yield_df: pd.DataFrame | None = None,
    sw_l1_index_df: pd.DataFrame | None = None,
) -> dict[str, object]:
    df = etf_df.copy()
    df["datetime"] = pd.to_datetime(df["date"])
    df = df.sort_values(["datetime", "symbol"]).drop_duplicates(["datetime", "symbol"])
    raw_close_p = df.pivot(index="datetime", columns="symbol", values="raw_close").astype(float)
    tr_close_p = df.pivot(index="datetime", columns="symbol", values="hfq_close").astype(float)
    amt_p = df.pivot(index="datetime", columns="symbol", values="amount").astype(float)
    feats = _compute_etf_features(
        tr_close_p,
        amt_p,
        raw_close_p,
        macro_yield_df=macro_yield_df,
        sw_l1_index_df=sw_l1_index_df,
    )

    last_idx = len(raw_close_p) - 1
    sig_day = raw_close_p.index[last_idx].strftime("%Y-%m-%d")
    weights = compute_etf_target_weights(
        cfg=cfg,
        day_idx=last_idx,
        tr_close_p=tr_close_p,
        raw_close_p=raw_close_p,
        feats=feats,
        current_nav=float(cfg.opening_cash),
    )
    allocations = []
    for sym, w in sorted(weights.items(), key=lambda x: -x[1]):
        px = float(raw_close_p.iloc[last_idx][sym])
        budget = float(cfg.opening_cash) * w
        lots = int((budget - 5.0) // (px * 100.0)) * 100
        allocations.append(
            {
                "symbol": sym,
                "category": ETF_CATEGORY_MAP.get(sym, "etf"),
                "target_weight": w,
                "reference_close": round(px, 4),
                "planned_units": max(0, lots),
                "estimated_notional_cny": round(max(0, lots) * px, 2),
            }
        )
    return {
        "schema_version": "qtrade.etf-30k-next-open-plan.v1",
        "strategy_name": cfg.name,
        "signal_session": sig_day,
        "execution_rule": "NEXT_TRADING_SESSION_OPEN_PRICE",
        "capital_cny": float(cfg.opening_cash),
        "target_allocations": allocations,
        "total_target_exposure": round(sum(weights.values()), 4),
        "live_trading_enabled": False,
        "external_order_transmission": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-date", default="", help="Optional YYYY-MM-DD cutoff (default: latest closed)"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("platform/runtime/opt_backtest"))
    parser.add_argument(
        "--seed-stock-dataset-id",
        default="",
        help="Optional archived dataset_id to seed incremental stock store",
    )
    parser.add_argument(
        "--bundle-root",
        type=Path,
        default=None,
        help="Optional unpacked qtrade-data directory (2,759 mainboard stocks from 20261210.rar)",
    )
    parser.add_argument(
        "--bundle-start-date",
        default="2023-01-01",
        help="Start date when seeding 2,759-stock live panel from --bundle-root",
    )
    parser.add_argument("--gcs-bucket", default="")
    parser.add_argument("--gcs-project", default="")
    parser.add_argument("--gcs-prefix", default="qtrade_research")
    parser.add_argument(
        "--gcs-auth", choices=("colab", "adc", "service_account_file"), default="adc"
    )
    parser.add_argument("--gcs-service-account-file", type=Path, default=None)
    parser.add_argument(
        "--skip-plan",
        action="store_true",
        help="Only update market data without generating T+1 order plan",
    )
    args = parser.parse_args()

    assert_simulation_safety()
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

    cutoff = args.target_date.strip() or effective_closed_date()
    print(f"[1/3] Incrementally updating 19-ETF panel through {cutoff}...")
    etf_df, etf_receipt = update_etf_19_panel_incremental(store=store, target_end=cutoff)
    es = etf_receipt["source_summary"]
    print(
        f"  19-ETF panel ready: {etf_receipt['symbol_count']} ETFs, "
        f"{etf_receipt['row_count']} rows, last_session={etf_receipt['last_session']} "
        f"(mode={es['mode']}, +{es['appended_rows']} rows)"
    )

    existing_2759, _ = store.load_live_panel_if_exists("ashare_bundle_2759_daily")
    if args.bundle_root is not None or existing_2759 is not None:
        src_desc = str(args.bundle_root) if args.bundle_root is not None else "GCS live panel"
        print(
            f"[2/3] Syncing 2,759-stock bundle ({src_desc}) "
            f"& incremental updates through {cutoff}..."
        )
        stock_df, stock_receipt = sync_bundle_mainboard_to_store(
            bundle_root=args.bundle_root or Path("."),
            store=store,
            panel_name="ashare_bundle_2759_daily",
            start_date=args.bundle_start_date,
            target_end=cutoff,
            etf_19_df=etf_df,
        )
    else:
        seed_df = None
        if args.seed_stock_dataset_id.strip():
            seed_df, _ = store.load_market_dataset(args.seed_stock_dataset_id.strip())

        print(f"[2/3] Incrementally updating A-share stock panel through {cutoff}...")
        stock_df, stock_receipt = update_stock_panel_incremental(
            store=store,
            symbols=DEFAULT_MAINBOARD_POOL,
            target_end=cutoff,
            seed_df=seed_df,
        )
    ss = stock_receipt["source_summary"]
    print(
        f"  Stock panel ready: {stock_receipt['symbol_count']} symbols, "
        f"{stock_receipt['row_count']} rows, last_session={stock_receipt['last_session']} "
        f"(mode={ss['mode']}, +{ss['appended_rows']} rows)"
    )

    print("[2.5/3] Syncing external Shenwan PIT industries, 31 L1 indices & CN/US yields...")
    pit_df, sw_idx_df, yield_df, ext_sum = sync_external_enrichment_data(
        store=store,
        start_date="2017-01-01",
        target_end=cutoff,
    )
    print(
        f"  External enrichment ready: {ext_sum.sw_l1_index_count} SW L1 indices "
        f"(last={ext_sum.sw_l1_last_session}), macro yields last={ext_sum.macro_yield_last_session}"
    )

    if args.skip_plan:
        return

    print("[3/3] Freezing T+1 Next-Open execution plans (Top20 100w & Personal 30k 19-ETF)...")
    equities = sorted(s for s in stock_df["symbol"].unique() if s not in {"sh510300", "sh511010"})
    ext_ctx = {
        "pit_industry_df": pit_df,
        "sw_l1_index_df": sw_idx_df,
        "macro_yield_df": yield_df,
        "etf_19_df": etf_df,
    }
    sig_a36_mm = SignalEngineConfig(
        feature_set="alpha36_enriched",
        cross_sectional_neutralize=True,
        industry_neutralize=True,
        label_horizon_sessions=5,
        secondary_horizon_sessions=15,
        secondary_horizon_weight=0.40,
        recency_halflife_sessions=500.0,
        multi_memory_blend_weight=0.45,
        score_ema_span=1,
        label_mode="open_to_open_vol_adjusted",
        model_family="lgbm_ridge_ensemble",
        refit_mode="expanding_walk_forward",
        train_sessions=360,
        validation_sessions=80,
        step_sessions=60,
    )
    sig_a48_raw = SignalEngineConfig(
        feature_set="alpha48_nextgen",
        cross_sectional_neutralize=True,
        industry_neutralize=True,
        label_horizon_sessions=5,
        secondary_horizon_sessions=15,
        secondary_horizon_weight=0.40,
        lgbm_loss="huber",
        recency_halflife_sessions=500.0,
        multi_memory_blend_weight=0.45,
        score_ema_span=1,
        label_mode="open_to_open_vol_adjusted",
        model_family="lgbm_ridge_ensemble",
        refit_mode="expanding_walk_forward",
        train_sessions=360,
        validation_sessions=80,
        step_sessions=60,
    )
    sc_36, _ = WalkForwardSignalEngine(sig_a36_mm).generate_signals(
        stock_df,
        benchmark_symbol=BENCHMARK_ETF,
        tradable_symbols=equities,
        external_context=ext_ctx,
    )
    sc_48, _ = WalkForwardSignalEngine(sig_a48_raw).generate_signals(
        stock_df,
        benchmark_symbol=BENCHMARK_ETF,
        tradable_symbols=equities,
        external_context=ext_ctx,
    )
    scores = blend_cross_architecture_scores(sc_36, sc_48, weight_a=0.50, ema_span=4)
    k_top = min(20, max(10, len(equities) // 2))
    top20_cfg = PortfolioOptimizationConfig(
        name="Top20_100w_v3_GrandEnsemble_WaterfallGuard_5d_Drop2",
        opening_cash=Decimal("1000000"),
        topk=k_top,
        retain_topk=max(k_top, 25) if k_top == 20 else k_top,
        max_drops_per_rebalance=2,
        rebalance_sessions=5,
        min_hold_sessions=5,
        max_hold_sessions=9999,
        base_target_exposure=Decimal("0.95"),
        position_sizing="inv_vol_conviction",
        cost_gate_score_z=0.15,
        anti_chase_daily_return=0.085,
        t1_cash_replenishment=True,
        max_per_industry=3,
        waterfall_breadth_threshold=0.16,
        waterfall_ret5_threshold=-0.045,
        waterfall_target_exposure=Decimal("0.00"),
    )
    top20_plan = freeze_next_open_plan(
        market_df=stock_df,
        scores=scores,
        portfolio_config=top20_cfg,
        current_holdings={},
        confirmed_cash_cny=Decimal("1000000"),
        is_review_session=True,
        pit_industry_df=pit_df,
    )
    top20_saved = store.save_frozen_plan(
        "top20_100w_5d_drop2", str(top20_plan["signal_session"]), top20_plan
    )

    etf_growth_cfg = ETFRotationConfig(
        name="Personal_30k_19ETF_Growth_v3_DefCompound",
        mode="opt_growth_cross_asset_ml",
        opening_cash=Decimal("30000"),
        review_sessions=25,
        min_hold_sessions=10,
        min_resize_cny=Decimal("2500"),
        max_gross_budget=0.95,
        max_equity_sleeve=0.92,
        use_sortino_efficiency=True,
        fast_breakdown_dd=0.060,
        defensive_full_compounding=True,
    )
    etf_plan = build_etf_30k_next_open_plan(
        etf_df,
        etf_growth_cfg,
        macro_yield_df=yield_df,
        sw_l1_index_df=sw_idx_df,
    )
    etf_saved = store.save_frozen_plan(
        "personal_30k_19etf_growth", str(etf_plan["signal_session"]), etf_plan
    )

    etf_safe_cfg = ETFRotationConfig(
        name="Personal_30k_19ETF_Safe",
        mode="opt_safe_cross_asset_vol_target",
        opening_cash=Decimal("30000"),
        review_sessions=10,
        min_hold_sessions=5,
        min_resize_cny=Decimal("3000"),
        max_equity_sleeve=0.28,
    )
    etf_safe_plan = build_etf_30k_next_open_plan(
        etf_df,
        etf_safe_cfg,
        macro_yield_df=yield_df,
        sw_l1_index_df=sw_idx_df,
    )
    etf_safe_saved = store.save_frozen_plan(
        "personal_30k_19etf", str(etf_safe_plan["signal_session"]), etf_safe_plan
    )

    out_plan_file = args.output_dir / "latest_next_open_plans.json"
    out_plan_file.write_text(
        json.dumps(
            {
                "top20_100w_plan": top20_plan,
                "top20_plan_uri": top20_saved["latest_uri"],
                "personal_30k_etf_plan": etf_plan,
                "personal_30k_etf_plan_uri": etf_saved["latest_uri"],
                "personal_30k_etf_safe_plan": etf_safe_plan,
                "personal_30k_etf_safe_plan_uri": etf_safe_saved["latest_uri"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"  Saved frozen T+1 plans -> {out_plan_file}")


if __name__ == "__main__":
    main()
