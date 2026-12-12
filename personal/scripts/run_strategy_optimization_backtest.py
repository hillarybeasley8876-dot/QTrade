"""End-to-end A-share strategy optimization & ablation backtest runner (Local / Colab / GCS).

Usage examples:
  # Run real A-share backtest (2021-2026) and archive artifacts to local GCS mirror:
  LIVE_TRADING_ENABLED=false python scripts/run_strategy_optimization_backtest.py \
      --data-source akshare_live --output-dir runtime/opt_backtest

  # Run in Colab and persist datasets + reports directly to Google Cloud Storage:
  LIVE_TRADING_ENABLED=false python scripts/run_strategy_optimization_backtest.py \
      --data-source akshare_live --gcs-bucket my-qtrade-bucket \
      --gcs-project my-gcp-project --gcs-auth colab
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qtrade.research.gcs_object_store import GCSResearchStore
from qtrade.research.strategy_optimization import (
    PortfolioBacktestReport,
    PortfolioOptimizationConfig,
    SignalEngineConfig,
    WalkForwardSignalEngine,
    assert_simulation_safety,
    run_portfolio_backtest,
)

BENCHMARK_ETF = "sh510300"  # CSI 300 ETF
DEFENSIVE_BOND_ETF = "sh511010"  # 5-Year China Treasury Bond ETF

# 48 liquid A-share Mainboard representatives across major CSI 300 sectors
DEFAULT_MAINBOARD_POOL: tuple[str, ...] = (
    "sh600519",
    "sh601318",
    "sh600036",
    "sh601166",
    "sh600900",
    "sh601899",
    "sh600276",
    "sh600887",
    "sh600309",
    "sh601012",
    "sh601888",
    "sh600030",
    "sh601398",
    "sh601288",
    "sh601088",
    "sh600028",
    "sh601668",
    "sh600690",
    "sh600809",
    "sh603259",
    "sh603288",
    "sh603501",
    "sh601688",
    "sh601601",
    "sh600048",
    "sh600104",
    "sh600585",
    "sh601919",
    "sh601766",
    "sz000858",
    "sz000333",
    "sz002594",
    "sz000651",
    "sz002415",
    "sz000001",
    "sz002475",
    "sz000568",
    "sz002352",
    "sz000725",
    "sz002714",
    "sz002371",
    "sz000063",
    "sz002230",
    "sz002027",
    "sz000776",
    "sz002142",
    "sz000538",
    "sz002241",
)


def _fetch_one_stock_sina(symbol: str, start_date: str, end_date: str) -> pd.DataFrame | None:
    import akshare as ak

    fetch_fn = getattr(ak, "stock_zh_a_hist_sina", None) or getattr(ak, "stock_zh_a_daily", None)
    if fetch_fn is None:
        raise RuntimeError("AkShare stock daily interface not found")

    raw = fetch_fn(symbol=symbol)
    hfq = fetch_fn(symbol=symbol, adjust="hfq")
    if raw is None or hfq is None or raw.empty or hfq.empty:
        return None

    raw = raw.copy()
    hfq = hfq.copy()
    raw["date"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    hfq["date"] = pd.to_datetime(hfq["date"]).dt.strftime("%Y-%m-%d")

    merged = pd.merge(
        raw[["date", "open", "high", "low", "close", "volume", "amount"]].rename(
            columns={
                "open": "raw_open",
                "high": "raw_high",
                "low": "raw_low",
                "close": "raw_close",
            }
        ),
        hfq[["date", "open", "high", "low", "close"]].rename(
            columns={
                "open": "hfq_open",
                "high": "hfq_high",
                "low": "hfq_low",
                "close": "hfq_close",
            }
        ),
        on="date",
        how="inner",
    )
    merged = merged[(merged["date"] >= start_date) & (merged["date"] <= end_date)].copy()
    merged["symbol"] = symbol
    return merged


def _fetch_one_etf_sina(symbol: str, start_date: str, end_date: str) -> pd.DataFrame | None:
    import akshare as ak

    etf = ak.fund_etf_hist_sina(symbol=symbol)
    if etf is None or etf.empty:
        return None
    etf = etf.copy()
    etf["date"] = pd.to_datetime(etf["date"]).dt.strftime("%Y-%m-%d")
    etf = etf[(etf["date"] >= start_date) & (etf["date"] <= end_date)].copy()
    out = pd.DataFrame(
        {
            "date": etf["date"],
            "symbol": symbol,
            "raw_open": etf["open"].astype(float),
            "raw_high": etf["high"].astype(float),
            "raw_low": etf["low"].astype(float),
            "raw_close": etf["close"].astype(float),
            "hfq_open": etf["open"].astype(float),
            "hfq_high": etf["high"].astype(float),
            "hfq_low": etf["low"].astype(float),
            "hfq_close": etf["close"].astype(float),
            "volume": etf["volume"].astype(float),
            "amount": etf["amount"].astype(float),
        }
    )
    return out


def fetch_akshare_market_panel(
    *,
    symbols: tuple[str, ...] = DEFAULT_MAINBOARD_POOL,
    start_date: str = "2020-06-01",
    end_date: str = "2026-12-09",
) -> pd.DataFrame:
    """Download real A-share RAW + HFQ daily bars and benchmark/bond ETFs sequentially.

    Sequential execution avoids V8 (py_mini_racer) global AddressPoolManager
    multi-thread crashes inside AkShare's Sina JS decoder and respects rate limits.
    """
    frames: list[pd.DataFrame] = []
    for etf_sym in (BENCHMARK_ETF, DEFENSIVE_BOND_ETF):
        try:
            res = _fetch_one_etf_sina(etf_sym, start_date, end_date)
            if res is not None and len(res) >= 200:
                frames.append(res)
        except Exception as exc:
            print(f"[WARN] Skipped ETF {etf_sym}: {type(exc).__name__}")

    for idx, sym in enumerate(symbols, start=1):
        try:
            res = _fetch_one_stock_sina(sym, start_date, end_date)
            if res is not None and len(res) >= 200:
                frames.append(res)
            if idx % 12 == 0:
                print(f"  Fetched {idx}/{len(symbols)} stocks...")
        except Exception as exc:
            print(f"[WARN] Skipped {sym}: {type(exc).__name__}")

    if len(frames) < 15:
        raise RuntimeError(f"Insufficient market data downloaded ({len(frames)} symbols)")
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["date", "symbol"]).reset_index(drop=True)
    return panel


def generate_synthetic_market_panel(
    *,
    n_stocks: int = 36,
    n_sessions: int = 900,
    seed: int = 20261025,
) -> pd.DataFrame:
    """Generate deterministic multi-regime synthetic A-share panel for offline tests."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-04", periods=n_sessions)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]

    # Bull -> Bear -> Sideways -> Vol-Recovery market regime drift
    t = np.linspace(0, 4 * np.pi, n_sessions)
    market_ret = 0.00025 + 0.0012 * np.sin(t) + rng.normal(0, 0.011, size=n_sessions)
    bench_close = 4.0 * np.cumprod(1.0 + market_ret)
    bond_ret = 0.00012 + rng.normal(0, 0.0012, size=n_sessions)
    bond_close = 100.0 * np.cumprod(1.0 + bond_ret)

    rows: list[pd.DataFrame] = []
    for sym, series_c, vol_base in (
        (BENCHMARK_ETF, bench_close, 4.0e8),
        (DEFENSIVE_BOND_ETF, bond_close, 1.5e8),
    ):
        op = series_c * (1.0 + rng.normal(0, 0.0015, size=n_sessions))
        hi = np.maximum(op, series_c) * (1.0 + np.abs(rng.normal(0, 0.002, size=n_sessions)))
        lo = np.minimum(op, series_c) * (1.0 - np.abs(rng.normal(0, 0.002, size=n_sessions)))
        vol = vol_base * np.exp(rng.normal(0, 0.2, size=n_sessions))
        rows.append(
            pd.DataFrame(
                {
                    "date": date_strs,
                    "symbol": sym,
                    "raw_open": np.round(op, 3),
                    "raw_high": np.round(hi, 3),
                    "raw_low": np.round(lo, 3),
                    "raw_close": np.round(series_c, 3),
                    "hfq_open": np.round(op, 3),
                    "hfq_high": np.round(hi, 3),
                    "hfq_low": np.round(lo, 3),
                    "hfq_close": np.round(series_c, 3),
                    "volume": np.round(vol),
                    "amount": np.round(vol * series_c),
                }
            )
        )

    latent_quality = np.zeros((n_sessions, n_stocks))
    for i in range(1, n_sessions):
        latent_quality[i] = 0.92 * latent_quality[i - 1] + rng.normal(0, 0.35, size=n_stocks)

    for j in range(n_stocks):
        sym = f"sh600{100 + j:03d}" if j % 2 == 0 else f"sz000{100 + j:03d}"
        beta = float(rng.uniform(0.65, 1.35))
        base_px = float(rng.uniform(12.0, 65.0))
        open_arr = np.zeros(n_sessions)
        close_arr = np.zeros(n_sessions)
        high_arr = np.zeros(n_sessions)
        low_arr = np.zeros(n_sessions)
        vol_arr = np.zeros(n_sessions)
        close_arr[0] = base_px
        open_arr[0] = base_px
        high_arr[0] = base_px * 1.01
        low_arr[0] = base_px * 0.99
        vol_arr[0] = 2.0e7

        for i in range(1, n_sessions):
            # Over-extended 1d jump tends to mean-revert; 10-20d smooth quality persists
            prev_ret = (close_arr[i - 1] / close_arr[i - 2] - 1.0) if i >= 2 else 0.0
            overnight = 0.35 * beta * market_ret[i] + 0.18 * prev_ret + rng.normal(0, 0.005)
            open_arr[i] = max(2.0, close_arr[i - 1] * (1.0 + np.clip(overnight, -0.095, 0.095)))
            alpha_drift = 0.0022 * np.tanh(latent_quality[i - 1, j]) - 0.15 * prev_ret
            intraday = 0.65 * beta * market_ret[i] + alpha_drift + rng.normal(0, 0.014)
            total_day = np.clip(
                (open_arr[i] / close_arr[i - 1]) * (1.0 + intraday) - 1.0, -0.098, 0.098
            )
            close_arr[i] = max(2.0, close_arr[i - 1] * (1.0 + total_day))
            high_arr[i] = max(open_arr[i], close_arr[i]) * (1.0 + abs(rng.normal(0, 0.006)))
            low_arr[i] = min(open_arr[i], close_arr[i]) * (1.0 - abs(rng.normal(0, 0.006)))
            vol_arr[i] = 2.0e7 * np.exp(rng.normal(0, 0.35) + 8.0 * abs(total_day))

        rows.append(
            pd.DataFrame(
                {
                    "date": date_strs,
                    "symbol": sym,
                    "raw_open": np.round(open_arr, 2),
                    "raw_high": np.round(high_arr, 2),
                    "raw_low": np.round(low_arr, 2),
                    "raw_close": np.round(close_arr, 2),
                    "hfq_open": np.round(open_arr, 2),
                    "hfq_high": np.round(high_arr, 2),
                    "hfq_low": np.round(low_arr, 2),
                    "hfq_close": np.round(close_arr, 2),
                    "volume": np.round(vol_arr),
                    "amount": np.round(vol_arr * close_arr),
                }
            )
        )

    return pd.concat(rows, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)


def run_optimization_suite(
    market_df: pd.DataFrame,
    *,
    store: GCSResearchStore,
    dataset_id: str,
    source_provider: str,
    save_dataset: bool = True,
) -> tuple[pd.DataFrame, dict[str, PortfolioBacktestReport], dict[str, Any]]:
    """Run Baseline vs 5-Stage Ablation across Platform (¥1M) and Personal (¥30k) tracks."""
    assert_simulation_safety()
    if save_dataset:
        ds_manifest = store.save_market_dataset(
            dataset_id,
            market_df,
            source_provider=source_provider,
            benchmark_symbol=BENCHMARK_ETF,
        )
    else:
        _, ds_manifest = store.load_market_dataset(dataset_id)

    tradable_equities = sorted(
        sym
        for sym in market_df["symbol"].unique()
        if sym not in {BENCHMARK_ETF, DEFENSIVE_BOND_ETF}
    )

    # 3 distinct signal engines for clean ablation without redundant refits:
    # S0: QTrade Baseline (native9 raw, static single fit, 1d close-to-close label)
    sig_cfg_baseline = SignalEngineConfig(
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
    # S1: + Horizon-Aligned Open-to-Open Vol-Adjusted Label + Expanding Walk-Forward Ensemble
    sig_cfg_o1 = SignalEngineConfig(
        feature_set="native9",
        cross_sectional_neutralize=False,
        label_horizon_sessions=5,
        label_mode="open_to_open_vol_adjusted",
        model_family="lgbm_ridge_ensemble",
        refit_mode="expanding_walk_forward",
        train_sessions=360,
        validation_sessions=80,
        step_sessions=60,
    )
    # S2: + Alpha24 Microstructure Factors + 3-MAD Winsorization + Size/Beta OLS Neutralization
    sig_cfg_o2 = SignalEngineConfig(
        feature_set="alpha24_micro",
        cross_sectional_neutralize=True,
        winsorize_mad=3.0,
        label_horizon_sessions=5,
        label_mode="open_to_open_vol_adjusted",
        model_family="lgbm_ridge_ensemble",
        refit_mode="expanding_walk_forward",
        train_sessions=360,
        validation_sessions=80,
        step_sessions=60,
    )

    print("[1/3] Training & generating walk-forward signals (Baseline / +O1 / +O2)...")
    scores_base, imp_base = WalkForwardSignalEngine(sig_cfg_baseline).generate_signals(
        market_df, benchmark_symbol=BENCHMARK_ETF, tradable_symbols=tradable_equities
    )
    scores_o1, imp_o1 = WalkForwardSignalEngine(sig_cfg_o1).generate_signals(
        market_df, benchmark_symbol=BENCHMARK_ETF, tradable_symbols=tradable_equities
    )
    scores_o2, imp_o2 = WalkForwardSignalEngine(sig_cfg_o2).generate_signals(
        market_df, benchmark_symbol=BENCHMARK_ETF, tradable_symbols=tradable_equities
    )

    # Align common evaluation start date across all 3 signal sets for fair comparison
    common_start = max(
        scores_base.index.get_level_values("datetime").min(),
        scores_o1.index.get_level_values("datetime").min(),
        scores_o2.index.get_level_values("datetime").min(),
    )
    scores_base = scores_base.loc[scores_base.index.get_level_values("datetime") >= common_start]
    scores_o1 = scores_o1.loc[scores_o1.index.get_level_values("datetime") >= common_start]
    scores_o2 = scores_o2.loc[scores_o2.index.get_level_values("datetime") >= common_start]

    k_platform = min(15, max(8, len(tradable_equities) // 3))

    experiments: list[
        tuple[
            str, str, pd.Series, SignalEngineConfig, dict[str, float], PortfolioOptimizationConfig
        ]
    ] = [
        # ---------------- TRACK A: PLATFORM INSTITUTIONAL / TOP-K (¥1,000,000) ----------------
        (
            "Platform_1M",
            "A0_Baseline_TopK",
            scores_base,
            sig_cfg_baseline,
            imp_base,
            PortfolioOptimizationConfig(
                name="A0_Baseline_TopK",
                opening_cash=Decimal("1000000"),
                topk=k_platform,
                retain_topk=k_platform,
                rebalance_sessions=5,
                min_hold_sessions=5,
                max_hold_sessions=25,
                base_target_exposure=Decimal("0.80"),
                regime_mode="none",
                t1_cash_replenishment=False,
                position_sizing="equal",
            ),
        ),
        (
            "Platform_1M",
            "A1_+HorizonLabel_WalkForward",
            scores_o1,
            sig_cfg_o1,
            imp_o1,
            PortfolioOptimizationConfig(
                name="A1_+HorizonLabel_WalkForward",
                opening_cash=Decimal("1000000"),
                topk=k_platform,
                retain_topk=k_platform,
                rebalance_sessions=5,
                min_hold_sessions=5,
                max_hold_sessions=25,
                base_target_exposure=Decimal("0.80"),
                regime_mode="none",
                t1_cash_replenishment=False,
                position_sizing="equal",
            ),
        ),
        (
            "Platform_1M",
            "A2_+Alpha24_Neutralized",
            scores_o2,
            sig_cfg_o2,
            imp_o2,
            PortfolioOptimizationConfig(
                name="A2_+Alpha24_Neutralized",
                opening_cash=Decimal("1000000"),
                topk=k_platform,
                retain_topk=k_platform,
                rebalance_sessions=5,
                min_hold_sessions=5,
                max_hold_sessions=25,
                base_target_exposure=Decimal("0.80"),
                regime_mode="none",
                t1_cash_replenishment=False,
                position_sizing="equal",
            ),
        ),
        (
            "Platform_1M",
            "A3_+Hysteresis_AntiChase_T1Replenish",
            scores_o2,
            sig_cfg_o2,
            imp_o2,
            PortfolioOptimizationConfig(
                name="A3_+Hysteresis_AntiChase_T1Replenish",
                opening_cash=Decimal("1000000"),
                topk=k_platform,
                retain_topk=min(len(tradable_equities), k_platform + 2),
                rebalance_sessions=5,
                min_hold_sessions=5,
                max_hold_sessions=25,
                base_target_exposure=Decimal("0.80"),
                cost_gate_score_z=0.12,
                anti_chase_daily_return=0.092,
                t1_cash_replenishment=True,
                position_sizing="equal",
            ),
        ),
        (
            "Platform_1M",
            "A4_Full_Optimized_DownsideVol_Regime",
            scores_o2,
            sig_cfg_o2,
            imp_o2,
            PortfolioOptimizationConfig(
                name="A4_Full_Optimized_DownsideVol_Regime",
                opening_cash=Decimal("1000000"),
                topk=k_platform,
                retain_topk=min(len(tradable_equities), k_platform + 2),
                rebalance_sessions=5,
                min_hold_sessions=5,
                max_hold_sessions=25,
                base_target_exposure=Decimal("0.82"),
                cost_gate_score_z=0.12,
                anti_chase_daily_return=0.092,
                t1_cash_replenishment=True,
                regime_mode="vol_targeted_trend",
                target_annual_vol=0.18,
                drawdown_derisk_start=None,
                drawdown_halt_limit=None,
                position_sizing="equal",
                defensive_etf_symbol=None,
            ),
        ),
        # ---------------- TRACK B: PERSONAL SMALL-CAPITAL P3/P4 (¥30,000) ----------------
        (
            "Personal_30k",
            "B0_Baseline_Personal_P3_S0",
            scores_base,
            sig_cfg_baseline,
            imp_base,
            PortfolioOptimizationConfig(
                name="B0_Baseline_Personal_P3_S0",
                opening_cash=Decimal("30000"),
                topk=5,
                retain_topk=5,
                rebalance_sessions=10,
                min_hold_sessions=5,
                max_hold_sessions=20,
                base_target_exposure=Decimal("0.50"),
                max_single_weight=Decimal("0.20"),
                min_order_notional=Decimal("1500"),
                cost_gate_roundtrip_Cap=Decimal("0.025"),
                regime_mode="binary_ma60_p3",
                t1_cash_replenishment=False,
                position_sizing="equal",
            ),
        ),
        (
            "Personal_30k",
            "B1_+Alpha24_WalkForward_Ensemble",
            scores_o2,
            sig_cfg_o2,
            imp_o2,
            PortfolioOptimizationConfig(
                name="B1_+Alpha24_WalkForward_Ensemble",
                opening_cash=Decimal("30000"),
                topk=5,
                retain_topk=5,
                rebalance_sessions=10,
                min_hold_sessions=5,
                max_hold_sessions=20,
                base_target_exposure=Decimal("0.50"),
                max_single_weight=Decimal("0.20"),
                min_order_notional=Decimal("1500"),
                cost_gate_roundtrip_Cap=Decimal("0.025"),
                regime_mode="binary_ma60_p3",
                t1_cash_replenishment=False,
                position_sizing="equal",
            ),
        ),
        (
            "Personal_30k",
            "B2_+3SlotFeeFloor_Hysteresis_T1Replenish",
            scores_o2,
            sig_cfg_o2,
            imp_o2,
            PortfolioOptimizationConfig(
                name="B2_+3SlotFeeFloor_Hysteresis_T1Replenish",
                opening_cash=Decimal("30000"),
                topk=3,
                retain_topk=5,
                rebalance_sessions=10,
                min_hold_sessions=5,
                max_hold_sessions=25,
                base_target_exposure=Decimal("0.72"),
                max_single_weight=Decimal("0.32"),
                min_order_notional=Decimal("4000"),
                cost_gate_score_z=0.15,
                cost_gate_roundtrip_Cap=Decimal("0.006"),
                anti_chase_daily_return=0.092,
                regime_mode="binary_ma60_p3",
                t1_cash_replenishment=True,
                position_sizing="inv_vol_conviction",
            ),
        ),
        (
            "Personal_30k",
            "B3_Full_Optimized_Personal_30k",
            scores_o2,
            sig_cfg_o2,
            imp_o2,
            PortfolioOptimizationConfig(
                name="B3_Full_Optimized_Personal_30k",
                opening_cash=Decimal("30000"),
                topk=3,
                retain_topk=5,
                rebalance_sessions=10,
                min_hold_sessions=5,
                max_hold_sessions=25,
                base_target_exposure=Decimal("0.78"),
                max_single_weight=Decimal("0.32"),
                min_order_notional=Decimal("4000"),
                cost_gate_score_z=0.15,
                cost_gate_roundtrip_Cap=Decimal("0.006"),
                anti_chase_daily_return=0.092,
                regime_mode="vol_targeted_trend",
                target_annual_vol=0.18,
                drawdown_derisk_start=None,
                drawdown_halt_limit=None,
                t1_cash_replenishment=True,
                position_sizing="inv_vol_conviction",
                defensive_etf_symbol=None,
            ),
        ),
    ]

    print("[2/3] Running TradingService + SellabilityLedger T+1 portfolio backtests...")
    reports: dict[str, PortfolioBacktestReport] = {}
    summary_rows: list[dict[str, Any]] = []
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    for track, exp_name, sc_series, sig_c, imp_map, port_c in experiments:
        rep = run_portfolio_backtest(
            market_df=market_df,
            scores=sc_series,
            portfolio_config=port_c,
            signal_config=sig_c,
            benchmark_symbol=BENCHMARK_ETF,
            feature_importances=imp_map,
        )
        reports[exp_name] = rep
        safe_exp_id = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in exp_name)
        run_id = f"{stamp}_{safe_exp_id}"
        latest_tag = (
            "platform_1m_optimized"
            if exp_name.startswith("A4_")
            else "personal_30k_optimized"
            if exp_name.startswith("B3_")
            else None
        )
        receipt = store.save_backtest_report(run_id, rep, update_latest_track=latest_tag)
        m = rep.metrics
        summary_rows.append(
            {
                "track": track,
                "strategy": exp_name,
                "total_return_pct": round(m.total_return_net * 100, 2),
                "cagr_pct": round(m.cagr_net * 100, 2),
                "benchmark_pct": round(m.benchmark_return * 100, 2),
                "excess_return_pct": round(m.excess_return_net * 100, 2),
                "sharpe": m.sharpe_ratio,
                "sortino": m.sortino_ratio,
                "calmar": m.calmar_ratio,
                "max_dd_pct": round(m.max_drawdown * 100, 2),
                "ann_vol_pct": round(m.annualized_volatility * 100, 2),
                "turnover_ann": m.turnover_annualized,
                "fees_cny": m.total_fees_cny,
                "fee_drag_pct": round(m.fee_drag_pct_of_initial * 100, 2),
                "avg_eq_exp_pct": round(m.avg_equity_exposure * 100, 1),
                "trades": m.trade_count,
                "report_uri": receipt["report_uri"],
            }
        )

    comparison_df = pd.DataFrame(summary_rows)
    print("[3/3] Persisting comparison suite & manifests to storage...")
    suite_receipt = store.save_comparison_suite(
        f"ablation_{stamp}",
        comparison_df,
        metadata={
            "dataset_manifest": ds_manifest,
            "top10_alpha24_features": dict(list(imp_o2.items())[:10]),
            "eval_first_session": reports["A0_Baseline_TopK"].equity_curve[0]["date"],
            "eval_last_session": reports["A0_Baseline_TopK"].equity_curve[-1]["date"],
            "tradable_equity_count": len(tradable_equities),
        },
    )
    return (
        comparison_df,
        reports,
        {"dataset": ds_manifest, "suite": suite_receipt, "top_features": imp_o2},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-source",
        choices=("akshare_live", "synthetic"),
        default="akshare_live",
        help="Market data source (real AkShare Sina history or offline synthetic multi-regime)",
    )
    parser.add_argument("--start-date", default="2020-06-01")
    parser.add_argument("--end-date", default="2026-12-09")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runtime/opt_backtest"),
        help="Local output & GCS mirror directory when --gcs-bucket is omitted",
    )
    parser.add_argument(
        "--gcs-bucket", default="", help="Optional Google Cloud Storage bucket name"
    )
    parser.add_argument("--gcs-project", default="", help="Google Cloud project ID for GCS client")
    parser.add_argument("--gcs-prefix", default="qtrade_research")
    parser.add_argument(
        "--gcs-auth",
        choices=("colab", "adc", "service_account_file"),
        default="colab",
    )
    parser.add_argument("--gcs-service-account-file", type=Path, default=None)
    parser.add_argument(
        "--load-dataset-id",
        default="",
        help="Reload an already archived dataset_id from GCS / local mirror instead of re-fetching",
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

    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    save_ds = True
    if args.load_dataset_id.strip():
        ds_id = args.load_dataset_id.strip()
        print(f"Loading SHA-256 verified market dataset '{ds_id}' from GCS store...")
        market_df, _ = store.load_market_dataset(ds_id)
        save_ds = False
    elif args.data_source == "akshare_live":
        print(
            f"Downloading real A-share RAW+HFQ daily data ({args.start_date} -> {args.end_date})..."
        )
        market_df = fetch_akshare_market_panel(start_date=args.start_date, end_date=args.end_date)
        ds_id = f"ashare_mainboard_{stamp}"
    else:
        print("Generating deterministic multi-regime synthetic A-share market data...")
        market_df = generate_synthetic_market_panel()
        ds_id = f"ashare_synthetic_{stamp}"

    comparison_df, _, meta = run_optimization_suite(
        market_df,
        store=store,
        dataset_id=ds_id,
        source_provider=args.data_source,
        save_dataset=save_ds,
    )

    out_csv = args.output_dir / "ablation_comparison.csv"
    out_json = args.output_dir / "ablation_summary.json"
    comparison_df.to_csv(out_csv, index=False)
    out_json.write_text(
        json.dumps(
            {
                "comparison": comparison_df.to_dict(orient="records"),
                "top_features": dict(list(meta["top_features"].items())[:12]),
                "dataset": {
                    k: meta["dataset"][k]
                    for k in (
                        "dataset_id",
                        "row_count",
                        "symbol_count",
                        "start_date",
                        "end_date",
                        "parquet_uri",
                        "parquet_sha256",
                    )
                },
                "suite_manifest_uri": meta["suite"]["manifest_uri"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\n=== QTRADE STRATEGY OPTIMIZATION & ABLATION BACKTEST RESULTS ===")
    print(comparison_df.drop(columns=["report_uri"]).to_string(index=False))
    print(f"\nSaved summary CSV -> {out_csv}")
    print(f"Saved summary JSON -> {out_json}")


if __name__ == "__main__":
    main()
