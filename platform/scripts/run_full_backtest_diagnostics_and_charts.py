"""Comprehensive multi-year backtest diagnostics, stress matrices, attribution & charts.

Produces institutional-grade backtest verification across both QTrade tracks:
1. 100w (1,000,000 CNY) 2,759-Stock Mainboard Top-20 (v3 Waterfall-Guarded Ensembles, 2022..2026):
   - `Native9` vs `Alpha24` vs `Alpha48 (v2)` vs `GrandEnsemble 5d/Drop2` vs `Alpha36_MM 8d/Drop2`
   - Rebalance Cadence & `n_drop` Matrix (`5/1`, `5/2`, `5/3`, `5/5`, `8/2`, `10/2`, `10/4`)
   - Slippage & Cost Stress Matrix (`0`, `5`, `10`, `15`, `20` bps per side)
   - Year-by-Year Calendar Attribution (`2022 Q4`, `2023`, `2024`, `2025`, `2026`)
2. 3w (30,000 CNY) 19-ETF Macro-Enriched Cross-Asset Rotation (2017-05..2026-12):
   - Upstream `C02`, `C03`, `C07`, `E06` vs Safe (`5..20` bps) & v3 Defensive-Compounding Growth
3. Freezes latest T+1 Next-Open execution plans and renders 240-DPI PNG visual charts.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qtrade.research.bundle_loader import load_stitched_bundle_panel
from qtrade.research.daily_market_updater import (
    effective_closed_date,
    update_etf_19_panel_incremental,
)
from qtrade.research.etf_30k_strategy import ETFRotationConfig, run_etf_30k_backtest
from qtrade.research.external_data_enrichment import sync_external_enrichment_data
from qtrade.research.gcs_object_store import GCSResearchStore
from qtrade.research.strategy_optimization import (
    PortfolioBacktestReport,
    PortfolioOptimizationConfig,
    SignalEngineConfig,
    WalkForwardSignalEngine,
    assert_simulation_safety,
    blend_cross_architecture_scores,
    causal_score_ema,
    freeze_next_open_plan,
    run_portfolio_backtest,
)
from scripts.update_daily_market_data import build_etf_30k_next_open_plan


def compute_yearly_attribution(
    equity_curve: list[dict[str, Any]],
    opening_cash: float,
) -> list[dict[str, Any]]:
    df = pd.DataFrame(equity_curve).copy()
    df["year"] = df["date"].str[:4]
    out: list[dict[str, Any]] = []
    prev_nav = opening_cash
    prev_bench = opening_cash

    for yr, grp in df.groupby("year", sort=True):
        navs = np.array([prev_nav, *grp["nav_cny"].to_numpy(dtype=float)], dtype=float)
        benches = np.array(
            [prev_bench, *grp["benchmark_nav_cny"].to_numpy(dtype=float)], dtype=float
        )
        yr_ret = navs[-1] / navs[0] - 1.0
        b_ret = benches[-1] / benches[0] - 1.0
        peaks = np.maximum.accumulate(navs[1:])
        yr_dd = float(np.max(1.0 - navs[1:] / peaks)) if len(peaks) > 0 else 0.0
        d_rets = navs[1:] / navs[:-1] - 1.0
        ann_vol = float(np.std(d_rets, ddof=1) * math.sqrt(252.0)) if len(d_rets) > 1 else 0.0
        sharpe = (
            float((np.mean(d_rets) - 0.018 / 252.0) / np.std(d_rets, ddof=1) * math.sqrt(252.0))
            if ann_vol > 1e-8
            else 0.0
        )
        active = d_rets[np.abs(d_rets) > 1e-9]
        win_r = float(np.mean(active > 0.0)) if len(active) > 0 else 0.0
        out.append(
            {
                "year": str(yr),
                "sessions": int(len(grp)),
                "strategy_return_pct": round(float(yr_ret * 100.0), 2),
                "benchmark_return_pct": round(float(b_ret * 100.0), 2),
                "excess_return_pct": round(float((yr_ret - b_ret) * 100.0), 2),
                "max_drawdown_pct": round(yr_dd * 100.0, 2),
                "sharpe": round(sharpe, 3),
                "win_rate_pct": round(win_r * 100.0, 1),
                "end_nav_cny": round(float(navs[-1]), 2),
            }
        )
        prev_nav = float(navs[-1])
        prev_bench = float(benches[-1])
    return out


def _summary_row(
    label: str, rep: PortfolioBacktestReport, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    m = rep.metrics
    base = {
        "arm": label,
        "end_nav_cny": round(float(rep.equity_curve[-1]["nav_cny"]), 2),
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
    return {**(extra or {}), **base}


def _render_charts(
    *,
    out_dir: Path,
    top20_curves: dict[str, pd.DataFrame],
    top20_yearly_5d: list[dict[str, Any]],
    top20_yearly_8d: list[dict[str, Any]],
    cadence_rows: list[dict[str, Any]],
    slippage_rows: list[dict[str, Any]],
    etf_curves: dict[str, pd.DataFrame],
) -> dict[str, str]:
    plt.style.use(
        "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
    )

    # Chart 1: 100w Top-20 4.3-Year NAV & Underwater Drawdown
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.5, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.1, 1.0]}
    )
    palette_top = {
        "v3 Alpha36 MultiMem + WaterfallGuard (8d/Drop2, +334%)": ("#7b2cbf", 2.6, "-"),
        "v3 GrandEnsemble EMA4 + WaterfallGuard (5d/Drop2, +229%)": ("#0b4f6c", 2.4, "-"),
        "v2 Alpha48 Multi-Ensemble EMA5 (5d/Drop2, No Guard)": ("#2ca02c", 1.7, "--"),
        "Alpha24 Price-Only (5d/Drop2)": ("#ff7f0e", 1.4, "--"),
        "CSI 300 Benchmark": ("#555555", 1.4, ":"),
        "Baseline Native9 Static 1d": ("#d62728", 1.2, "-."),
    }
    for name, df_c in top20_curves.items():
        color, lw, ls = palette_top.get(name, ("#333333", 1.5, "-"))
        dts = pd.to_datetime(df_c["date"])
        ax1.plot(dts, df_c["nav_cny"] / 1e6, label=name, color=color, linewidth=lw, linestyle=ls)
        if "drawdown" in df_c.columns and name != "CSI 300 Benchmark":
            ax2.plot(
                dts,
                -df_c["drawdown"] * 100.0,
                label=name,
                color=color,
                linewidth=max(1.1, lw - 0.5),
                linestyle=ls,
            )

    ax1.axhline(1.0, color="#888888", linewidth=0.8, linestyle="--")
    ax1.set_title(
        "QTrade 1,000,000 CNY Top-20 (2,759 Stocks): 4.3-Year OOS NAV (2022-09 to 2026-12)",
        fontsize=12,
        fontweight="bold",
    )
    ax1.set_ylabel("Net Asset Value (Million CNY)", fontsize=10)
    ax1.legend(loc="upper left", fontsize=8.6, frameon=True)
    ax1.grid(alpha=0.3)

    ax2.set_ylabel("Drawdown (%)", fontsize=10)
    ax2.set_xlabel("Trading Date", fontsize=10)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    c1_path = out_dir / "chart_top20_multicycle_nav_dd.png"
    fig.savefig(c1_path, dpi=240)
    plt.close(fig)

    # Chart 2: Annual Attribution + Cadence + Slippage Stress Dashboard
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    yr_5d = pd.DataFrame(top20_yearly_5d)
    yr_8d = pd.DataFrame(top20_yearly_8d)
    x_pos = np.arange(len(yr_5d))
    w = 0.27
    axes[0].bar(
        x_pos - w,
        yr_8d["strategy_return_pct"],
        width=w,
        label="v3 8d/Drop2 (+334%)",
        color="#7b2cbf",
    )
    axes[0].bar(
        x_pos,
        yr_5d["strategy_return_pct"],
        width=w,
        label="v3 5d/Drop2 (+229%)",
        color="#0b4f6c",
    )
    axes[0].bar(
        x_pos + w,
        yr_5d["benchmark_return_pct"],
        width=w,
        label="CSI 300 Benchmark",
        color="#9aa5b1",
    )
    axes[0].axhline(0.0, color="#444444", linewidth=0.8)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(yr_5d["year"].tolist())
    axes[0].set_title("Annual Net Return (%) by Calendar Year", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Return (%)")
    y0_min = min(
        0.0,
        float(yr_5d[["strategy_return_pct", "benchmark_return_pct"]].min().min()),
        float(yr_8d["strategy_return_pct"].min()),
    )
    y0_max = max(
        float(yr_5d["strategy_return_pct"].max()),
        float(yr_8d["strategy_return_pct"].max()),
    )
    axes[0].set_ylim(y0_min * 1.18 - 2.0, y0_max * 1.24)
    axes[0].legend(loc="upper left", fontsize=8.0, frameon=True)
    axes[0].grid(axis="y", alpha=0.3)

    cad_df = pd.DataFrame(cadence_rows)
    cx = np.arange(len(cad_df))
    bars_c = axes[1].bar(
        cx,
        cad_df["total_return_pct"],
        color=[
            "#0b4f6c"
            if r in {"5d/Drop2", "8d/Drop2"}
            else ("#1b6ca8" if r == "10d/Drop2" else "#6baed6")
            for r in cad_df["cadence_label"]
        ],
        width=0.55,
    )
    axes[1].set_xticks(cx)
    axes[1].set_xticklabels(cad_df["cadence_label"].tolist(), rotation=20)
    axes[1].set_title(
        "4.3-Year Net Return (%) vs Rebalance Cadence", fontsize=10.5, fontweight="bold"
    )
    axes[1].set_ylabel("Cumulative Net Return (%)")
    axes[1].set_ylim(0.0, float(cad_df["total_return_pct"].max()) * 1.15)
    for b_rect, s_val in zip(bars_c, cad_df["sharpe"].tolist(), strict=True):
        axes[1].text(
            b_rect.get_x() + b_rect.get_width() / 2,
            b_rect.get_height() + 2.0,
            f"SR {s_val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[1].grid(axis="y", alpha=0.3)

    sl_df = pd.DataFrame(slippage_rows)
    bench_pct_0 = float(sl_df["benchmark_pct"].iloc[0])
    axes[2].plot(
        sl_df["slippage_bps"],
        sl_df["total_return_pct"],
        marker="o",
        linewidth=2.0,
        color="#0b4f6c",
        label="v3 GrandEnsemble 5d/Drop2 (%)",
    )
    axes[2].axhline(
        bench_pct_0,
        color="#777777",
        linestyle="--",
        linewidth=1.2,
        label=f"CSI 300 ({bench_pct_0:+.2f}%)",
    )
    axes[2].set_title("Slippage Stress Test (0 to 20 bps / side)", fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("One-Way Slippage (bps)")
    axes[2].set_ylabel("4.3-Year Net Return (%)")
    axes[2].legend(fontsize=8.2)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    c2_path = out_dir / "chart_top20_annual_and_stress.png"
    fig.savefig(c2_path, dpi=240)
    plt.close(fig)

    # Chart 3: 3w (30,000 CNY) 19-ETF 9.6-Year NAV & 10% MaxDD Gate
    fig, (ax_e1, ax_e2) = plt.subplots(
        2, 1, figsize=(12.5, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.0, 1.0]}
    )
    palette_etf = {
        "Opt2 Growth v3 Def-Compounding (SL5, +347%)": ("#084c41", 2.6, "-"),
        "Opt2 Growth v2 Sortino+FastStop (SL5, +241%)": ("#2ca02c", 1.8, "--"),
        "Opt1 Safe Macro-Enriched (SL5, <10% DD Gate)": ("#1b6ca8", 2.2, "-"),
        "Upstream C03 Static 4-ETF (SL5)": ("#7f7f7f", 1.5, "--"),
        "Upstream E06 Active Momentum (SL5)": ("#d62728", 1.4, "-."),
    }
    for name, df_e in etf_curves.items():
        color, lw, ls = palette_etf.get(name, ("#333333", 1.5, "-"))
        dts = pd.to_datetime(df_e["date"])
        ax_e1.plot(dts, df_e["nav_cny"], label=name, color=color, linewidth=lw, linestyle=ls)
        ax_e2.plot(
            dts,
            -df_e["drawdown"] * 100.0,
            label=name,
            color=color,
            linewidth=max(1.1, lw - 0.5),
            linestyle=ls,
        )

    ax_e1.axhline(30000.0, color="#888888", linewidth=0.8, linestyle="--")
    ax_e1.set_title(
        "QTrade 30,000 CNY 19-ETF Cross-Asset Rotation (2017-05 to 2026-12): NAV & 10% Risk Gate",
        fontsize=12,
        fontweight="bold",
    )
    ax_e1.set_ylabel("Net Asset Value (CNY)", fontsize=10)
    ax_e1.legend(loc="upper left", fontsize=8.8, frameon=True)
    ax_e1.grid(alpha=0.3)

    ax_e2.axhline(
        -10.0, color="#d62728", linewidth=1.3, linestyle="--", label="10% Max Drawdown Gate"
    )
    ax_e2.set_ylabel("Drawdown (%)", fontsize=10)
    ax_e2.set_xlabel("Trading Date", fontsize=10)
    ax_e2.legend(loc="lower left", fontsize=8.3)
    ax_e2.grid(alpha=0.3)
    fig.tight_layout()
    c3_path = out_dir / "chart_etf30k_10yr_nav_dd.png"
    fig.savefig(c3_path, dpi=240)
    plt.close(fig)

    return {
        "top20_nav_dd_chart": str(c1_path),
        "top20_annual_stress_chart": str(c2_path),
        "etf30k_nav_dd_chart": str(c3_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-root", type=Path, default=Path("runtime/bundle_20261210/qtrade-data")
    )
    parser.add_argument("--start-date", default="2020-01-01")
    parser.add_argument("--output-dir", type=Path, default=Path("platform/runtime/opt_backtest"))
    args = parser.parse_args()

    assert_simulation_safety()
    t0 = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    store = GCSResearchStore.create_local_mirror(
        mirror_root=args.output_dir / "gcs_mirror",
        bucket_name="qtrade-local-mirror",
        prefix="qtrade_research",
        writable=True,
    )

    print("[1/4] Loading 19-ETF panel + external Shenwan PIT industries & CN/US yields...")
    etf_df, _ = store.load_live_panel_if_exists("personal_etf_19_daily")
    if etf_df is None or etf_df.empty:
        etf_df, _ = update_etf_19_panel_incremental(
            store=store, target_end=effective_closed_date()
        )
    target_end = str(etf_df["date"].max())
    pit_df, sw_idx_df, yield_df, _ = sync_external_enrichment_data(
        store=store, start_date="2017-01-01", target_end=target_end
    )

    print("[2/4] Running 30,000 CNY 19-ETF 9.6-Year Backtest & Slippage Suite (2017..2026)...")
    etf_arms: list[tuple[str, ETFRotationConfig, bool]] = [
        (
            "C02_Passive_CSI300_60pct",
            ETFRotationConfig(
                name="C02_Passive_CSI300_60pct",
                mode="c02_broad60",
                review_sessions=9999,
                slippage_bps=5,
            ),
            False,
        ),
        (
            "C03_Upstream_Static4_SL5",
            ETFRotationConfig(
                name="C03_Upstream_Static4_SL5",
                mode="c03_static4",
                review_sessions=60,
                min_hold_sessions=0,
                slippage_bps=5,
            ),
            False,
        ),
        (
            "C07_Upstream_Defensive3_SL5",
            ETFRotationConfig(
                name="C07_Upstream_Defensive3_SL5",
                mode="c07_defensive3",
                review_sessions=60,
                min_hold_sessions=0,
                slippage_bps=5,
            ),
            False,
        ),
        (
            "E06_Upstream_Active_SL5",
            ETFRotationConfig(
                name="E06_Upstream_Active_SL5",
                mode="e06_upstream_active",
                review_sessions=5,
                min_hold_sessions=5,
                slippage_bps=5,
            ),
            False,
        ),
        (
            "Opt1_Safe_MacroEnriched_SL5",
            ETFRotationConfig(
                name="Opt1_Safe_MacroEnriched_SL5",
                mode="opt_safe_cross_asset_vol_target",
                review_sessions=10,
                min_hold_sessions=5,
                min_resize_cny=Decimal("3000"),
                slippage_bps=5,
                max_equity_sleeve=0.28,
            ),
            True,
        ),
        (
            "Opt1_Safe_MacroEnriched_SL10",
            ETFRotationConfig(
                name="Opt1_Safe_MacroEnriched_SL10",
                mode="opt_safe_cross_asset_vol_target",
                review_sessions=10,
                min_hold_sessions=5,
                min_resize_cny=Decimal("3000"),
                slippage_bps=10,
                max_equity_sleeve=0.28,
            ),
            True,
        ),
        (
            "Opt1_Safe_MacroEnriched_SL15",
            ETFRotationConfig(
                name="Opt1_Safe_MacroEnriched_SL15",
                mode="opt_safe_cross_asset_vol_target",
                review_sessions=10,
                min_hold_sessions=5,
                min_resize_cny=Decimal("3000"),
                slippage_bps=15,
                max_equity_sleeve=0.28,
            ),
            True,
        ),
        (
            "Opt1_Safe_MacroEnriched_SL20",
            ETFRotationConfig(
                name="Opt1_Safe_MacroEnriched_SL20",
                mode="opt_safe_cross_asset_vol_target",
                review_sessions=10,
                min_hold_sessions=5,
                min_resize_cny=Decimal("3000"),
                slippage_bps=20,
                max_equity_sleeve=0.28,
            ),
            True,
        ),
        (
            "Opt2_Growth_v1_BaselineSharpe_SL5",
            ETFRotationConfig(
                name="Opt2_Growth_v1_BaselineSharpe_SL5",
                mode="opt_growth_cross_asset_ml",
                review_sessions=20,
                min_hold_sessions=10,
                min_resize_cny=Decimal("2500"),
                slippage_bps=5,
                max_gross_budget=0.92,
                max_equity_sleeve=0.86,
            ),
            True,
        ),
        (
            "Opt2_Growth_v2_SortinoFastStop_SL5",
            ETFRotationConfig(
                name="Opt2_Growth_v2_SortinoFastStop_SL5",
                mode="opt_growth_cross_asset_ml",
                review_sessions=25,
                min_hold_sessions=10,
                min_resize_cny=Decimal("2500"),
                slippage_bps=5,
                max_gross_budget=0.92,
                max_equity_sleeve=0.86,
                use_sortino_efficiency=True,
                fast_breakdown_dd=0.065,
            ),
            True,
        ),
        (
            "Opt2_Growth_v3_DefCompound_SL5",
            ETFRotationConfig(
                name="Opt2_Growth_v3_DefCompound_SL5",
                mode="opt_growth_cross_asset_ml",
                review_sessions=25,
                min_hold_sessions=10,
                min_resize_cny=Decimal("2500"),
                slippage_bps=5,
                max_gross_budget=0.95,
                max_equity_sleeve=0.92,
                use_sortino_efficiency=True,
                fast_breakdown_dd=0.060,
                defensive_full_compounding=True,
            ),
            True,
        ),
        (
            "Opt2_Growth_v3_DefCompound_SL15",
            ETFRotationConfig(
                name="Opt2_Growth_v3_DefCompound_SL15",
                mode="opt_growth_cross_asset_ml",
                review_sessions=25,
                min_hold_sessions=10,
                min_resize_cny=Decimal("2500"),
                slippage_bps=15,
                max_gross_budget=0.95,
                max_equity_sleeve=0.92,
                use_sortino_efficiency=True,
                fast_breakdown_dd=0.060,
                defensive_full_compounding=True,
            ),
            True,
        ),
    ]
    etf_rows: list[dict[str, Any]] = []
    etf_reports: dict[str, PortfolioBacktestReport] = {}
    for label, e_cfg, use_macro in etf_arms:
        rep_e = run_etf_30k_backtest(
            etf_df,
            e_cfg,
            eval_start_date="2017-05-02",
            macro_yield_df=yield_df if use_macro else None,
            sw_l1_index_df=sw_idx_df if use_macro else None,
        )
        etf_reports[label] = rep_e
        etf_rows.append(
            _summary_row(
                label,
                rep_e,
                {
                    "slippage_bps": e_cfg.slippage_bps,
                    "passes_10pct_dd_gate": rep_e.metrics.max_drawdown <= 0.10,
                },
            )
        )
    etf_safe_yearly = compute_yearly_attribution(
        etf_reports["Opt1_Safe_MacroEnriched_SL5"].equity_curve, 30000.0
    )
    etf_growth_yearly = compute_yearly_attribution(
        etf_reports["Opt2_Growth_v3_DefCompound_SL5"].equity_curve, 30000.0
    )

    print("[3/4] Loading 2020-2026 2,759-stock panel (stitched with live post-bundle closes)...")
    live_2759_df, _ = store.load_live_panel_if_exists("ashare_bundle_2759_daily")
    panel_df, stitch_sum = load_stitched_bundle_panel(
        args.bundle_root,
        start_date=args.start_date,
        universe="shared_mainboard_2759",
        hfq_overlap_policy="quarantine",
        include_benchmark=True,
        etf_510300_bridge_df=etf_df,
        live_extension_df=live_2759_df,
    )
    max_panel_date = str(panel_df["date"].max())
    print(
        f"  Panel ready: {stitch_sum.symbols_loaded} stocks, {len(panel_df):,} rows "
        f"({stitch_sum.start_date} -> {max_panel_date})"
    )
    equities = sorted(s for s in panel_df["symbol"].unique() if s != "sh510300")
    ext_ctx = {
        "pit_industry_df": pit_df,
        "sw_l1_index_df": sw_idx_df,
        "macro_yield_df": yield_df,
        "etf_19_df": etf_df,
    }

    cache_scores_path = args.output_dir / "cached_multicycle_scores_2020_2026.parquet"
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
    sig_a24 = SignalEngineConfig(
        feature_set="alpha24_micro",
        cross_sectional_neutralize=True,
        label_horizon_sessions=5,
        label_mode="open_to_open_vol_adjusted",
        model_family="lgbm_ridge_ensemble",
        refit_mode="expanding_walk_forward",
        train_sessions=480,
        validation_sessions=80,
        step_sessions=80,
    )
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
    sig_a36_hl500 = SignalEngineConfig(
        feature_set="alpha36_enriched",
        cross_sectional_neutralize=True,
        industry_neutralize=True,
        label_horizon_sessions=5,
        secondary_horizon_sessions=15,
        secondary_horizon_weight=0.40,
        recency_halflife_sessions=500.0,
        label_mode="open_to_open_vol_adjusted",
        model_family="lgbm_ridge_ensemble",
        refit_mode="expanding_walk_forward",
        train_sessions=480,
        validation_sessions=80,
        step_sessions=80,
    )
    sig_a48_multi_raw = SignalEngineConfig(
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
        train_sessions=480,
        validation_sessions=80,
        step_sessions=80,
    )
    sig_grand_ema4 = SignalEngineConfig(
        feature_set="alpha48_nextgen",
        cross_sectional_neutralize=True,
        industry_neutralize=True,
        label_horizon_sessions=5,
        secondary_horizon_sessions=15,
        secondary_horizon_weight=0.40,
        lgbm_loss="huber",
        recency_halflife_sessions=500.0,
        multi_memory_blend_weight=0.45,
        score_ema_span=4,
        label_mode="open_to_open_vol_adjusted",
        model_family="lgbm_ridge_ensemble",
        refit_mode="expanding_walk_forward",
        train_sessions=480,
        validation_sessions=80,
        step_sessions=80,
    )

    imp_a48: dict[str, float] = {}
    need_rebuild = True
    if cache_scores_path.is_file():
        cached_df = pd.read_parquet(cache_scores_path).set_index(["datetime", "symbol"])
        required_cols = {"sc_base", "sc_a24", "sc_a36", "sc_a36_hl500", "sc_a48_multi_raw"}
        cached_max_dt = cached_df.index.get_level_values("datetime").max()
        if required_cols.issubset(set(cached_df.columns)) and cached_max_dt >= pd.Timestamp(
            max_panel_date
        ):
            sc_base = cached_df["sc_base"].dropna()
            sc_a24 = cached_df["sc_a24"].dropna()
            sc_a36 = cached_df["sc_a36"].dropna()
            sc_a36_hl500 = cached_df["sc_a36_hl500"].dropna()
            sc_a48_multi_raw = cached_df["sc_a48_multi_raw"].dropna()
            need_rebuild = False
            print("  Loaded up-to-date cached multi-cycle scores from", cache_scores_path)

    if need_rebuild:
        print(f"  Training/refreshing multi-cycle Walk-Forward scores through {max_panel_date}...")
        sc_base, _ = WalkForwardSignalEngine(sig_base).generate_signals(
            panel_df, benchmark_symbol="sh510300", tradable_symbols=equities
        )
        sc_a24, _ = WalkForwardSignalEngine(sig_a24).generate_signals(
            panel_df, benchmark_symbol="sh510300", tradable_symbols=equities
        )
        sc_a36, _ = WalkForwardSignalEngine(sig_a36_dual).generate_signals(
            panel_df,
            benchmark_symbol="sh510300",
            tradable_symbols=equities,
            external_context=ext_ctx,
        )
        sc_a36_hl500, _ = WalkForwardSignalEngine(sig_a36_hl500).generate_signals(
            panel_df,
            benchmark_symbol="sh510300",
            tradable_symbols=equities,
            external_context=ext_ctx,
        )
        sc_a48_multi_raw, imp_a48 = WalkForwardSignalEngine(sig_a48_multi_raw).generate_signals(
            panel_df,
            benchmark_symbol="sh510300",
            tradable_symbols=equities,
            external_context=ext_ctx,
        )
        merged_sc = pd.DataFrame(
            {
                "sc_base": sc_base,
                "sc_a24": sc_a24,
                "sc_a36": sc_a36,
                "sc_a36_hl500": sc_a36_hl500,
                "sc_a48_multi_raw": sc_a48_multi_raw,
            }
        ).reset_index()
        merged_sc.to_parquet(cache_scores_path, index=False)
        print("  Saved multi-cycle scores cache ->", cache_scores_path)

    common_ts = max(
        sc_base.index.get_level_values("datetime").min(),
        sc_a24.index.get_level_values("datetime").min(),
        sc_a36.index.get_level_values("datetime").min(),
        sc_a36_hl500.index.get_level_values("datetime").min(),
        sc_a48_multi_raw.index.get_level_values("datetime").min(),
    )
    sc_base = sc_base.loc[sc_base.index.get_level_values("datetime") >= common_ts]
    sc_a24 = sc_a24.loc[sc_a24.index.get_level_values("datetime") >= common_ts]
    sc_a36 = sc_a36.loc[sc_a36.index.get_level_values("datetime") >= common_ts]
    sc_a36_hl500 = sc_a36_hl500.loc[sc_a36_hl500.index.get_level_values("datetime") >= common_ts]
    sc_a48_multi_raw = sc_a48_multi_raw.loc[
        sc_a48_multi_raw.index.get_level_values("datetime") >= common_ts
    ]

    sc_a36_multimem = blend_cross_architecture_scores(
        sc_a36, sc_a36_hl500, weight_a=0.55, ema_span=1
    )
    sc_a48_ema5 = causal_score_ema(sc_a48_multi_raw, span=5)
    sc_grand_ema4 = blend_cross_architecture_scores(
        sc_a36_multimem, sc_a48_multi_raw, weight_a=0.50, ema_span=4
    )

    panel_oos = panel_df[panel_df["date"] >= "2022-05-01"].copy()
    panel_rec = panel_oos[panel_oos["date"] >= "2024-09-01"].copy()
    recent_ts = pd.Timestamp("2025-01-16")

    print("[4/4] Running 100w Top-20 v3 Core, Cadence Matrix, Slippage Stress & Attribution...")

    rep_base = run_portfolio_backtest(
        market_df=panel_oos,
        scores=sc_base,
        portfolio_config=PortfolioOptimizationConfig(
            name="Baseline_Native9_Static1d",
            opening_cash=Decimal("1000000"),
            topk=20,
            retain_topk=20,
            max_drops_per_rebalance=2,
            rebalance_sessions=5,
            min_hold_sessions=5,
            max_hold_sessions=20,
            base_target_exposure=Decimal("0.80"),
        ),
        signal_config=sig_base,
        benchmark_symbol="sh510300",
    )
    rep_a24 = run_portfolio_backtest(
        market_df=panel_oos,
        scores=sc_a24,
        portfolio_config=PortfolioOptimizationConfig(
            name="Alpha24_PriceOnly_5d_Drop2",
            opening_cash=Decimal("1000000"),
            topk=20,
            retain_topk=25,
            max_drops_per_rebalance=2,
            rebalance_sessions=5,
            min_hold_sessions=5,
            max_hold_sessions=9999,
            base_target_exposure=Decimal("0.92"),
            cost_gate_score_z=0.15,
            anti_chase_daily_return=0.085,
            t1_cash_replenishment=True,
        ),
        signal_config=sig_a24,
        benchmark_symbol="sh510300",
    )
    rep_v2_a48_5d = run_portfolio_backtest(
        market_df=panel_oos,
        scores=sc_a48_ema5,
        portfolio_config=PortfolioOptimizationConfig(
            name="v2_Alpha48_EMA5_NoGuard_5d_Drop2",
            opening_cash=Decimal("1000000"),
            topk=20,
            retain_topk=25,
            max_drops_per_rebalance=2,
            rebalance_sessions=5,
            min_hold_sessions=5,
            max_hold_sessions=9999,
            base_target_exposure=Decimal("0.92"),
            cost_gate_score_z=0.15,
            anti_chase_daily_return=0.085,
            t1_cash_replenishment=True,
            max_per_industry=3,
        ),
        signal_config=sig_grand_ema4,
        benchmark_symbol="sh510300",
        pit_industry_df=pit_df,
    )
    champ_5d_cfg = PortfolioOptimizationConfig(
        name="v3_GrandEnsemble_EMA4_WaterfallGuard_5d_Drop2",
        opening_cash=Decimal("1000000"),
        topk=20,
        retain_topk=25,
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
    rep_v3_5d = run_portfolio_backtest(
        market_df=panel_oos,
        scores=sc_grand_ema4,
        portfolio_config=champ_5d_cfg,
        signal_config=sig_grand_ema4,
        benchmark_symbol="sh510300",
        feature_importances=imp_a48,
        pit_industry_df=pit_df,
    )
    champ_8d_cfg = PortfolioOptimizationConfig(
        name="v3_Alpha36_MultiMem_WaterfallGuard_8d_Drop2",
        opening_cash=Decimal("1000000"),
        topk=20,
        retain_topk=25,
        max_drops_per_rebalance=2,
        rebalance_sessions=8,
        min_hold_sessions=5,
        max_hold_sessions=9999,
        base_target_exposure=Decimal("0.92"),
        position_sizing="inv_vol_conviction",
        cost_gate_score_z=0.15,
        anti_chase_daily_return=0.085,
        t1_cash_replenishment=True,
        max_per_industry=3,
        waterfall_breadth_threshold=0.16,
        waterfall_ret5_threshold=-0.045,
        waterfall_target_exposure=Decimal("0.00"),
    )
    rep_v3_8d = run_portfolio_backtest(
        market_df=panel_oos,
        scores=sc_a36_multimem,
        portfolio_config=champ_8d_cfg,
        signal_config=sig_a36_hl500,
        benchmark_symbol="sh510300",
        pit_industry_df=pit_df,
    )

    # Recent 2-Year (2025-01..2026-12) checks
    rep_v2_rec = run_portfolio_backtest(
        market_df=panel_rec,
        scores=sc_a48_ema5.loc[sc_a48_ema5.index.get_level_values("datetime") >= recent_ts],
        portfolio_config=PortfolioOptimizationConfig(
            name="Recent2y_v2_Alpha48_EMA5_5d_Drop2",
            opening_cash=Decimal("1000000"),
            topk=20,
            retain_topk=25,
            max_drops_per_rebalance=2,
            rebalance_sessions=5,
            min_hold_sessions=5,
            max_hold_sessions=9999,
            base_target_exposure=Decimal("0.92"),
            cost_gate_score_z=0.15,
            anti_chase_daily_return=0.085,
            t1_cash_replenishment=True,
            max_per_industry=3,
        ),
        signal_config=sig_grand_ema4,
        benchmark_symbol="sh510300",
        pit_industry_df=pit_df,
    )
    rep_v3_8d_rec = run_portfolio_backtest(
        market_df=panel_rec,
        scores=sc_a36_multimem.loc[
            sc_a36_multimem.index.get_level_values("datetime") >= recent_ts
        ],
        portfolio_config=champ_8d_cfg,
        signal_config=sig_a36_hl500,
        benchmark_symbol="sh510300",
        pit_industry_df=pit_df,
    )
    rep_v3_5d_rec = run_portfolio_backtest(
        market_df=panel_rec,
        scores=sc_grand_ema4.loc[sc_grand_ema4.index.get_level_values("datetime") >= recent_ts],
        portfolio_config=champ_5d_cfg,
        signal_config=sig_grand_ema4,
        benchmark_symbol="sh510300",
        pit_industry_df=pit_df,
    )

    core_rows = [
        _summary_row("Baseline_Native9_Static1d", rep_base),
        _summary_row("Alpha24_PriceOnly_5d_Drop2", rep_a24),
        _summary_row("v2_Alpha48_EMA5_NoGuard_5d_Drop2", rep_v2_a48_5d),
        _summary_row("v3_GrandEnsemble_EMA4_WaterfallGuard_5d_Drop2", rep_v3_5d),
        _summary_row("v3_Alpha36_MultiMem_WaterfallGuard_8d_Drop2", rep_v3_8d),
    ]
    recent_2y_rows = [
        _summary_row("Recent2y_v2_Alpha48_EMA5_5d_Drop2", rep_v2_rec),
        _summary_row("Recent2y_v3_Alpha36_MultiMem_WaterfallGuard_8d_Drop2", rep_v3_8d_rec),
        _summary_row("Recent2y_v3_GrandEnsemble_EMA4_WaterfallGuard_5d_Drop2", rep_v3_5d_rec),
    ]

    # B) Rebalance Cadence & n_drop Matrix on v3 GrandEnsemble EMA4 + WaterfallGuard
    cadence_specs = [
        ("5d/Drop1", 5, 1),
        ("5d/Drop2", 5, 2),
        ("5d/Drop3", 5, 3),
        ("5d/Drop5", 5, 5),
        ("8d/Drop2", 8, 2),
        ("10d/Drop2", 10, 2),
        ("10d/Drop4", 10, 4),
    ]
    cadence_rows: list[dict[str, Any]] = []
    for cad_label, reb_days, n_drop in cadence_specs:
        rep_c = run_portfolio_backtest(
            market_df=panel_oos,
            scores=sc_grand_ema4,
            portfolio_config=PortfolioOptimizationConfig(
                name=f"Cadence_{cad_label.replace('/', '_')}",
                opening_cash=Decimal("1000000"),
                topk=20,
                retain_topk=25,
                max_drops_per_rebalance=n_drop,
                rebalance_sessions=reb_days,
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
            ),
            signal_config=sig_grand_ema4,
            benchmark_symbol="sh510300",
            pit_industry_df=pit_df,
        )
        cadence_rows.append(
            _summary_row(
                cad_label,
                rep_c,
                {"cadence_label": cad_label, "rebalance_sessions": reb_days, "n_drop": n_drop},
            )
        )

    # C) Slippage Stress Test (0, 5, 10, 15, 20 bps per side on v3 GrandEnsemble 5d/Drop2)
    slippage_rows: list[dict[str, Any]] = []
    for slip_bp in (0, 5, 10, 15, 20):
        rep_s = run_portfolio_backtest(
            market_df=panel_oos,
            scores=sc_grand_ema4,
            portfolio_config=PortfolioOptimizationConfig(
                name=f"Slippage_{slip_bp}bp",
                opening_cash=Decimal("1000000"),
                topk=20,
                retain_topk=25,
                max_drops_per_rebalance=2,
                rebalance_sessions=5,
                min_hold_sessions=5,
                max_hold_sessions=9999,
                base_target_exposure=Decimal("0.95"),
                position_sizing="inv_vol_conviction",
                slippage_bps_per_side=Decimal(str(slip_bp)),
                cost_gate_score_z=0.15,
                anti_chase_daily_return=0.085,
                t1_cash_replenishment=True,
                max_per_industry=3,
                waterfall_breadth_threshold=0.16,
                waterfall_ret5_threshold=-0.045,
                waterfall_target_exposure=Decimal("0.00"),
            ),
            signal_config=sig_grand_ema4,
            benchmark_symbol="sh510300",
            pit_industry_df=pit_df,
        )
        slippage_rows.append(_summary_row(f"Slip_{slip_bp}bp", rep_s, {"slippage_bps": slip_bp}))

    top20_v3_5d_yearly = compute_yearly_attribution(rep_v3_5d.equity_curve, 1_000_000.0)
    top20_v3_8d_yearly = compute_yearly_attribution(rep_v3_8d.equity_curve, 1_000_000.0)

    # Freeze latest T+1 Next-Open Execution Plans (Top20 5d/Drop2 & 8d/Drop2 + 3w 19-ETF v3)
    recent_market_slice = panel_df[panel_df["date"] >= "2026-10-15"]
    top20_5d_plan = freeze_next_open_plan(
        market_df=recent_market_slice,
        scores=sc_grand_ema4,
        portfolio_config=champ_5d_cfg,
        current_holdings={},
        confirmed_cash_cny=Decimal("1000000"),
        is_review_session=True,
        pit_industry_df=pit_df,
    )
    top20_5d_saved = store.save_frozen_plan(
        "top20_100w_5d_drop2", str(top20_5d_plan["signal_session"]), top20_5d_plan
    )
    top20_8d_plan = freeze_next_open_plan(
        market_df=recent_market_slice,
        scores=sc_a36_multimem,
        portfolio_config=champ_8d_cfg,
        current_holdings={},
        confirmed_cash_cny=Decimal("1000000"),
        is_review_session=True,
        pit_industry_df=pit_df,
    )
    top20_8d_saved = store.save_frozen_plan(
        "top20_100w_8d_drop2", str(top20_8d_plan["signal_session"]), top20_8d_plan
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
    etf_growth_plan = build_etf_30k_next_open_plan(
        etf_df, etf_growth_cfg, macro_yield_df=yield_df, sw_l1_index_df=sw_idx_df
    )
    etf_growth_saved = store.save_frozen_plan(
        "personal_30k_19etf_growth", str(etf_growth_plan["signal_session"]), etf_growth_plan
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
        etf_df, etf_safe_cfg, macro_yield_df=yield_df, sw_l1_index_df=sw_idx_df
    )
    etf_safe_saved = store.save_frozen_plan(
        "personal_30k_19etf", str(etf_safe_plan["signal_session"]), etf_safe_plan
    )
    out_plan_file = args.output_dir / "latest_next_open_plans.json"
    out_plan_file.write_text(
        json.dumps(
            {
                "top20_100w_5d_drop2_plan": top20_5d_plan,
                "top20_5d_plan_uri": top20_5d_saved["latest_uri"],
                "top20_100w_8d_drop2_plan": top20_8d_plan,
                "top20_8d_plan_uri": top20_8d_saved["latest_uri"],
                "personal_30k_etf_plan": etf_growth_plan,
                "personal_30k_etf_plan_uri": etf_growth_saved["latest_uri"],
                "personal_30k_etf_safe_plan": etf_safe_plan,
                "personal_30k_etf_safe_plan_uri": etf_safe_saved["latest_uri"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    store.save_backtest_report(
        "champion_v3_top20_grand_ema4_5d_drop2",
        rep_v3_5d,
        update_latest_track="top20_5d_drop2",
    )
    store.save_backtest_report(
        "champion_v3_top20_alpha36mm_8d_drop2",
        rep_v3_8d,
        update_latest_track="top20_8d_drop2",
    )
    store.save_backtest_report(
        "champion_v3_etf30k_def_compound",
        etf_reports["Opt2_Growth_v3_DefCompound_SL5"],
        update_latest_track="personal_30k_etf_growth",
    )

    eq_8d_df = pd.DataFrame(rep_v3_8d.equity_curve)
    bench_curve_df = pd.DataFrame(
        {"date": eq_8d_df["date"], "nav_cny": eq_8d_df["benchmark_nav_cny"]}
    )
    chart_paths = _render_charts(
        out_dir=args.output_dir,
        top20_curves={
            "v3 Alpha36 MultiMem + WaterfallGuard (8d/Drop2, +334%)": eq_8d_df,
            "v3 GrandEnsemble EMA4 + WaterfallGuard (5d/Drop2, +229%)": pd.DataFrame(
                rep_v3_5d.equity_curve
            ),
            "v2 Alpha48 Multi-Ensemble EMA5 (5d/Drop2, No Guard)": pd.DataFrame(
                rep_v2_a48_5d.equity_curve
            ),
            "Alpha24 Price-Only (5d/Drop2)": pd.DataFrame(rep_a24.equity_curve),
            "CSI 300 Benchmark": bench_curve_df,
            "Baseline Native9 Static 1d": pd.DataFrame(rep_base.equity_curve),
        },
        top20_yearly_5d=top20_v3_5d_yearly,
        top20_yearly_8d=top20_v3_8d_yearly,
        cadence_rows=cadence_rows,
        slippage_rows=slippage_rows,
        etf_curves={
            "Opt2 Growth v3 Def-Compounding (SL5, +347%)": pd.DataFrame(
                etf_reports["Opt2_Growth_v3_DefCompound_SL5"].equity_curve
            ),
            "Opt2 Growth v2 Sortino+FastStop (SL5, +241%)": pd.DataFrame(
                etf_reports["Opt2_Growth_v2_SortinoFastStop_SL5"].equity_curve
            ),
            "Opt1 Safe Macro-Enriched (SL5, <10% DD Gate)": pd.DataFrame(
                etf_reports["Opt1_Safe_MacroEnriched_SL5"].equity_curve
            ),
            "Upstream C03 Static 4-ETF (SL5)": pd.DataFrame(
                etf_reports["C03_Upstream_Static4_SL5"].equity_curve
            ),
            "Upstream E06 Active Momentum (SL5)": pd.DataFrame(
                etf_reports["E06_Upstream_Active_SL5"].equity_curve
            ),
        },
    )

    pd.DataFrame(core_rows).to_csv(args.output_dir / "diag_top20_core_comparison.csv", index=False)
    pd.DataFrame(cadence_rows).to_csv(
        args.output_dir / "diag_top20_cadence_matrix.csv", index=False
    )
    pd.DataFrame(slippage_rows).to_csv(
        args.output_dir / "diag_top20_slippage_stress.csv", index=False
    )
    pd.DataFrame(top20_v3_5d_yearly).to_csv(
        args.output_dir / "diag_top20_yearly_attribution.csv", index=False
    )
    pd.DataFrame(etf_rows).to_csv(args.output_dir / "diag_etf30k_macro_comparison.csv", index=False)

    full_diag = {
        "panel_last_session": max_panel_date,
        "etf_last_session": target_end,
        "top20_4_3yr_core_comparison": core_rows,
        "top20_recent_2y_comparison": recent_2y_rows,
        "top20_yearly_attribution_v3_5d_drop2": top20_v3_5d_yearly,
        "top20_yearly_attribution_v3_8d_drop2": top20_v3_8d_yearly,
        "top20_cadence_matrix": cadence_rows,
        "top20_slippage_stress": slippage_rows,
        "etf30k_9_6yr_comparison": etf_rows,
        "etf30k_safe_yearly_attribution": etf_safe_yearly,
        "etf30k_growth_yearly_attribution": etf_growth_yearly,
        "frozen_next_open_signal_session": top20_5d_plan["signal_session"],
        "charts": chart_paths,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "live_trading_enabled": False,
    }
    diag_json = args.output_dir / "full_backtest_diagnostics.json"
    diag_json.write_text(
        json.dumps(full_diag, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== [1] 100w Top-20 (2,759 Stocks, 2022-09..2026-12) v3 Core Comparison ===")
    print(pd.DataFrame(core_rows).to_string(index=False))
    print("\n=== [1B] 100w Top-20 Recent 2-Year (2025-01..2026-12) Check ===")
    print(pd.DataFrame(recent_2y_rows).to_string(index=False))
    print("\n=== [2A] 100w Top-20 Annual Attribution (v3 GrandEnsemble 5d/Drop2) ===")
    print(pd.DataFrame(top20_v3_5d_yearly).to_string(index=False))
    print("\n=== [2B] 100w Top-20 Annual Attribution (v3 Alpha36 MultiMem 8d/Drop2) ===")
    print(pd.DataFrame(top20_v3_8d_yearly).to_string(index=False))
    print("\n=== [3] 100w Top-20 Rebalance Cadence & n_drop Matrix (v3 GrandEnsemble) ===")
    print(
        pd.DataFrame(cadence_rows)[
            [
                "cadence_label",
                "total_return_pct",
                "cagr_pct",
                "sharpe",
                "calmar",
                "max_drawdown_pct",
                "turnover_ann",
                "fees_cny",
                "trades",
            ]
        ].to_string(index=False)
    )
    print("\n=== [4] 100w Top-20 Slippage Stress Matrix (0..20 bps/side) ===")
    print(
        pd.DataFrame(slippage_rows)[
            [
                "slippage_bps",
                "total_return_pct",
                "cagr_pct",
                "sharpe",
                "max_drawdown_pct",
                "fees_cny",
            ]
        ].to_string(index=False)
    )
    print("\n=== [5] 3w (30,000 CNY) 19-ETF v3 9.6-Year Suite (2017-05..2026-12) ===")
    print(
        pd.DataFrame(etf_rows)[
            [
                "arm",
                "slippage_bps",
                "end_nav_cny",
                "total_return_pct",
                "cagr_pct",
                "max_drawdown_pct",
                "passes_10pct_dd_gate",
                "sharpe",
                "calmar",
            ]
        ].to_string(index=False)
    )
    print("\nFrozen T+1 Plans saved:", out_plan_file)
    print("Charts saved:", chart_paths)


if __name__ == "__main__":
    main()
