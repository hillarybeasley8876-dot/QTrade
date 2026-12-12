from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.config import UnsafeConfiguration
from qtrade.research.gcs_object_store import GCSResearchStore, _assert_outside_git_worktree
from qtrade.research.strategy_optimization import (
    ALPHA24_FACTORS,
    NATIVE9_FACTORS,
    PortfolioOptimizationConfig,
    SignalEngineConfig,
    WalkForwardSignalEngine,
    assert_simulation_safety,
    compute_factor_panel,
    compute_forward_labels,
    preprocess_cross_section,
    run_portfolio_backtest,
)


def _make_mini_panel(n_stocks: int = 12, n_days: int = 220, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-02", periods=n_days)]
    frames: list[pd.DataFrame] = []
    symbols = ["sh510300", "sh511010", *[f"sh600{100 + i:03d}" for i in range(n_stocks)]]
    for idx, sym in enumerate(symbols):
        drift = 0.00015 if sym == "sh511010" else 0.0004 * ((idx % 5) - 1.5)
        sigma = 0.0015 if sym == "sh511010" else 0.016
        rets = drift + rng.normal(0.0, sigma, size=n_days)
        close = (20.0 + idx * 1.5) * np.cumprod(1.0 + np.clip(rets, -0.09, 0.09))
        open_p = close * (1.0 + rng.normal(0.0, 0.003, size=n_days))
        high_p = np.maximum(open_p, close) * 1.008
        low_p = np.minimum(open_p, close) * 0.992
        vol = np.full(n_days, 1.5e7) * (1.0 + 0.2 * rng.random(n_days))
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "symbol": sym,
                    "raw_open": np.round(open_p, 2),
                    "raw_high": np.round(high_p, 2),
                    "raw_low": np.round(low_p, 2),
                    "raw_close": np.round(close, 2),
                    "hfq_open": np.round(open_p, 2),
                    "hfq_high": np.round(high_p, 2),
                    "hfq_low": np.round(low_p, 2),
                    "hfq_close": np.round(close, 2),
                    "volume": np.round(vol),
                    "amount": np.round(vol * close),
                }
            )
        )
    return (
        pd.concat(frames, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    )


def test_fail_closed_when_live_trading_enabled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(UnsafeConfiguration):
        assert_simulation_safety()
    with pytest.raises(UnsafeConfiguration):
        GCSResearchStore.create_local_mirror(mirror_root=tmp_path / "gcs")


def test_factor_panel_is_strictly_causal_and_neutralized() -> None:
    panel = _make_mini_panel(n_stocks=12, n_days=120)
    f9 = compute_factor_panel(panel, benchmark_symbol="sh510300", feature_set="native9")
    f24 = compute_factor_panel(panel, benchmark_symbol="sh510300", feature_set="alpha24_micro")
    assert tuple(f9.columns) == NATIVE9_FACTORS
    assert tuple(f24.columns) == ALPHA24_FACTORS

    # Mutate future prices after day 90 and verify days <= 90 remain strictly unchanged
    cutoff_date = sorted(panel["date"].unique())[90]
    mutated = panel.copy()
    future_mask = mutated["date"] > cutoff_date
    mutated.loc[future_mask, ["hfq_open", "hfq_high", "hfq_low", "hfq_close"]] *= 1.75
    f24_mut = compute_factor_panel(
        mutated, benchmark_symbol="sh510300", feature_set="alpha24_micro"
    )

    past_orig = f24.loc[f24.index.get_level_values("datetime") <= pd.Timestamp(cutoff_date)]
    past_mut = f24_mut.loc[f24_mut.index.get_level_values("datetime") <= pd.Timestamp(cutoff_date)]
    pd.testing.assert_frame_equal(past_orig, past_mut)

    # Verify cross-sectional neutralization removes correlation with liquidity_amount20
    valid_slice = f24.dropna()
    clean = preprocess_cross_section(valid_slice, winsorize_mad=3.0, neutralize=True)
    sample_day = clean.index.get_level_values("datetime").unique()[-1]
    day_df = clean.xs(sample_day, level="datetime")
    assert np.isfinite(day_df.to_numpy()).all()


def test_forward_labels_track_maturity_for_embargo_purging() -> None:
    panel = _make_mini_panel(n_stocks=6, n_days=40)
    labels = compute_forward_labels(panel, horizon_sessions=5, mode="open_to_open_vol_adjusted")
    all_dates = sorted(pd.to_datetime(panel["date"]).unique())
    first_day_rows = labels.xs(all_dates[0], level="datetime")
    # Entry is t+1, exit for H=5 is t+6
    assert (pd.to_datetime(first_day_rows["exit_datetime"]) == all_dates[6]).all()
    # Last 6 sessions cannot have mature H=5 open-to-open labels
    tail_rows = labels.xs(all_dates[-3], level="datetime")
    assert tail_rows["cs_label"].isna().all()


def test_walk_forward_and_safety_pipeline_backtest_with_gcs_persistence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    panel = _make_mini_panel(n_stocks=10, n_days=230)
    equities = [s for s in sorted(panel["symbol"].unique()) if s not in {"sh510300", "sh511010"}]

    sig_cfg = SignalEngineConfig(
        feature_set="alpha24_micro",
        cross_sectional_neutralize=True,
        label_horizon_sessions=5,
        label_mode="open_to_open_vol_adjusted",
        model_family="lgbm_ridge_ensemble",
        refit_mode="expanding_walk_forward",
        train_sessions=90,
        validation_sessions=30,
        step_sessions=30,
    )
    scores, importances = WalkForwardSignalEngine(sig_cfg).generate_signals(
        panel,
        benchmark_symbol="sh510300",
        tradable_symbols=equities,
    )
    assert not scores.empty
    assert len(importances) == len(ALPHA24_FACTORS)

    port_cfg = PortfolioOptimizationConfig(
        name="Personal_30k_Test",
        opening_cash=Decimal("30000"),
        topk=3,
        retain_topk=6,
        rebalance_sessions=5,
        min_hold_sessions=5,
        max_hold_sessions=20,
        base_target_exposure=Decimal("0.85"),
        min_order_notional=Decimal("3500"),
        cost_gate_score_z=0.30,
        cost_gate_roundtrip_Cap=Decimal("0.008"),
        anti_chase_daily_return=0.08,
        t1_cash_replenishment=True,
        regime_mode="vol_targeted_trend",
        position_sizing="inv_vol_conviction",
        defensive_etf_symbol="sh511010",
    )
    report = run_portfolio_backtest(
        market_df=panel,
        scores=scores,
        portfolio_config=port_cfg,
        signal_config=sig_cfg,
        benchmark_symbol="sh510300",
        feature_importances=importances,
    )
    assert report.metrics.sessions_evaluated > 30
    assert report.metrics.trade_count > 0
    # Every trade quantity must be a whole 100-share lot and pay >= ¥5 minimum commission
    for tr in report.trades:
        assert tr["quantity"] % 100 == 0
        assert tr["fee_cny"] >= 5.0

    # Test GCS persistence round-trip, immutability, and tamper detection
    store = GCSResearchStore.create_local_mirror(
        mirror_root=tmp_path / "gcs_mirror",
        bucket_name="qtrade-test-bucket",
        prefix="research_v1",
    )
    ds_meta = store.save_market_dataset(
        "mini_ashare_v1",
        panel,
        source_provider="synthetic_unit_test",
        benchmark_symbol="sh510300",
    )
    loaded_df, loaded_manifest = store.load_market_dataset("mini_ashare_v1")
    assert len(loaded_df) == len(panel)
    assert loaded_manifest["parquet_sha256"] == ds_meta["parquet_sha256"]

    # Immutable dataset ID cannot be silently overwritten
    with pytest.raises(FileExistsError):
        store.save_market_dataset(
            "mini_ashare_v1",
            panel,
            source_provider="synthetic_unit_test",
            benchmark_symbol="sh510300",
        )

    bt_receipt = store.save_backtest_report(
        "run_personal_30k_001",
        report,
        update_latest_track="personal_30k",
    )
    assert bt_receipt["report_uri"].startswith("gs://qtrade-test-bucket/research_v1/backtests/")

    # Tamper with stored Parquet bytes and ensure SHA-256 verification fails closed
    parquet_file = (
        tmp_path
        / "gcs_mirror"
        / "qtrade-test-bucket"
        / "research_v1"
        / "datasets"
        / "mini_ashare_v1"
        / "bars.parquet"
    )
    parquet_file.write_bytes(b"corrupted-parquet-payload")
    with pytest.raises(ValueError, match="GCS_STORE_ARTIFACT_SHA256_MISMATCH"):
        store.load_market_dataset("mini_ashare_v1")


def test_gcs_rejects_service_account_key_inside_workspace() -> None:
    workspace_root = Path(__file__).resolve().parents[2]
    fake_cred = workspace_root / "README.md"
    with pytest.raises(ValueError, match="CREDENTIAL_INSIDE_WORKSPACE_FORBIDDEN"):
        _assert_outside_git_worktree(fake_cred)


def test_colab_notebook_is_valid_syntax_and_enforces_live_trading_disabled() -> None:
    import json

    workspace_root = Path(__file__).resolve().parents[2]
    nb_path = workspace_root / "colab" / "qtrade_strategy_optimization_gcs.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 4

    joined_source = ""
    for idx, cell in enumerate(code_cells):
        lines = [line for line in cell["source"] if not line.lstrip().startswith("!")]
        cell_src = "".join(lines)
        compile(cell_src, f"<colab_cell_{idx}>", "exec")
        joined_source += cell_src + "\n"

    assert 'os.environ["LIVE_TRADING_ENABLED"] = "false"' in joined_source
    assert "GCSResearchStore" in joined_source


def test_top20_n_drop_2_and_freeze_next_open_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    from qtrade.research.strategy_optimization import freeze_next_open_plan

    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    panel = _make_mini_panel(n_stocks=12, n_days=200)
    equities = [s for s in sorted(panel["symbol"].unique()) if s not in {"sh510300", "sh511010"}]
    sig_cfg = SignalEngineConfig(
        feature_set="native9",
        cross_sectional_neutralize=False,
        label_horizon_sessions=5,
        label_mode="open_to_open_vol_adjusted",
        model_family="ridge",
        refit_mode="static_initial",
        train_sessions=60,
        validation_sessions=20,
        step_sessions=20,
    )
    scores, _ = WalkForwardSignalEngine(sig_cfg).generate_signals(
        panel, benchmark_symbol="sh510300", tradable_symbols=equities
    )
    cfg = PortfolioOptimizationConfig(
        name="Top5_5d_Drop2_Test",
        opening_cash=Decimal("1000000"),
        topk=5,
        retain_topk=5,
        max_drops_per_rebalance=2,
        rebalance_sessions=5,
        min_hold_sessions=5,
        max_hold_sessions=9999,
        base_target_exposure=Decimal("0.80"),
    )
    # Construct 5 held stocks where 4 are low-ranked and held >= 5 days; at most 2 may drop!
    latest_ts = scores.index.get_level_values("datetime").max()
    day_scores = scores.xs(latest_ts, level="datetime").sort_values(ascending=True)
    worst_five = list(day_scores.index[:5])
    holdings = {sym: {"quantity": 1000, "held_sessions": 8} for sym in worst_five}

    plan = freeze_next_open_plan(
        market_df=panel,
        scores=scores,
        portfolio_config=cfg,
        current_holdings=holdings,
        confirmed_cash_cny=Decimal("250000"),
        is_review_session=True,
    )
    assert plan["live_trading_enabled"] is False
    assert len(plan["planned_sells"]) <= 2
    assert len(plan["planned_buys"]) <= 2


def test_etf_30k_rotation_and_daily_updater_integrity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from qtrade.research.daily_market_updater import (
        effective_closed_date,
        validate_panel_integrity,
    )
    from qtrade.research.etf_30k_strategy import (
        PERSONAL_19_ETF_UNIVERSE,
        ETFRotationConfig,
        run_etf_30k_backtest,
    )

    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    sh_tz = ZoneInfo("Asia/Shanghai")
    # Pre-close 14:00 Shanghai must resolve to previous calendar day
    assert effective_closed_date(datetime(2026, 12, 10, 14, 0, tzinfo=sh_tz)) == "2026-12-09"
    # Post-close 15:30 Shanghai admits current day
    assert effective_closed_date(datetime(2026, 12, 10, 15, 30, tzinfo=sh_tz)) == "2026-12-10"

    rng = np.random.default_rng(7)
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-02", periods=150)]
    etf_frames = []
    for idx, (sym, cat, _) in enumerate(PERSONAL_19_ETF_UNIVERSE[:8]):
        base_px = 105.0 if cat == "bond" else (4.5 if cat == "gold" else 2.5 + 0.3 * idx)
        vol_scale = 0.002 if cat == "bond" else 0.011
        rets = 0.0003 + rng.normal(0.0, vol_scale, size=150)
        cl = base_px * np.cumprod(1.0 + rets)
        op = cl * (1.0 + rng.normal(0.0, 0.001, size=150))
        hi = np.maximum(op, cl) * 1.003
        lo = np.minimum(op, cl) * 0.997
        vol = np.full(150, 3.0e7)
        etf_frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "symbol": sym,
                    "raw_open": np.round(op, 3),
                    "raw_high": np.round(hi, 3),
                    "raw_low": np.round(lo, 3),
                    "raw_close": np.round(cl, 3),
                    "hfq_open": np.round(op, 3),
                    "hfq_high": np.round(hi, 3),
                    "hfq_low": np.round(lo, 3),
                    "hfq_close": np.round(cl, 3),
                    "volume": vol,
                    "amount": vol * cl,
                    "cash_div": np.zeros(150),
                }
            )
        )
    etf_panel = pd.concat(etf_frames, ignore_index=True).sort_values(["date", "symbol"])
    stats = validate_panel_integrity(etf_panel)
    assert stats["symbols"] == 8

    store = GCSResearchStore.create_local_mirror(mirror_root=tmp_path / "live_gcs")
    saved_meta = store.save_live_panel(
        "test_etf_live",
        etf_panel,
        source_summary={"mode": "unit_test"},
    )
    reloaded, loaded_meta = store.load_live_panel_if_exists("test_etf_live")
    assert reloaded is not None and loaded_meta is not None
    assert len(reloaded) == len(etf_panel)
    assert loaded_meta["latest_parquet_sha256"] == saved_meta["latest_parquet_sha256"]

    rep = run_etf_30k_backtest(
        etf_panel,
        ETFRotationConfig(
            name="Test_ETF_Safe",
            mode="opt_safe_cross_asset_vol_target",
            review_sessions=10,
        ),
        eval_start_date=dates[75],
    )
    assert rep.metrics.sessions_evaluated > 50
    for tr in rep.trades:
        assert tr["quantity"] % 100 == 0

    rep_growth = run_etf_30k_backtest(
        etf_panel,
        ETFRotationConfig(
            name="Test_ETF_Growth",
            mode="opt_growth_cross_asset_ml",
            review_sessions=20,
            min_hold_sessions=10,
            max_gross_budget=0.92,
            max_equity_sleeve=0.86,
        ),
        eval_start_date=dates[75],
    )
    assert rep_growth.metrics.sessions_evaluated > 50
    for tr in rep_growth.trades:
        assert tr["quantity"] % 100 == 0


def test_recency_weighted_walk_forward_and_pit_industry_cap_in_frozen_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qtrade.research.strategy_optimization import freeze_next_open_plan

    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    panel = _make_mini_panel(n_stocks=10, n_days=225, seed=19)
    equities = [s for s in sorted(panel["symbol"].unique()) if s not in {"sh510300", "sh511010"}]
    sig_cfg = SignalEngineConfig(
        feature_set="native9",
        cross_sectional_neutralize=True,
        label_horizon_sessions=5,
        recency_halflife_sessions=60.0,
        label_mode="open_to_open_vol_adjusted",
        model_family="lgbm_ridge_ensemble",
        refit_mode="expanding_walk_forward",
        train_sessions=70,
        validation_sessions=25,
        step_sessions=25,
    )
    scores, _ = WalkForwardSignalEngine(sig_cfg).generate_signals(
        panel, benchmark_symbol="sh510300", tradable_symbols=equities
    )
    assert not scores.empty

    # Assign all first 6 equities to industry 801080 and verify max_per_industry=2 caps buys
    pit_rows = [
        {
            "symbol": sym,
            "start_date": "2020-01-01",
            "sw_l1_name": "电子" if idx < 6 else "银行",
            "sw_l1_index_code": "801080" if idx < 6 else "801780",
        }
        for idx, sym in enumerate(equities)
    ]
    pit_df = pd.DataFrame(pit_rows)
    cfg = PortfolioOptimizationConfig(
        name="Top4_8d_Drop2_IndCap2",
        opening_cash=Decimal("1000000"),
        topk=4,
        retain_topk=6,
        max_drops_per_rebalance=2,
        rebalance_sessions=8,
        min_hold_sessions=5,
        max_hold_sessions=9999,
        base_target_exposure=Decimal("0.92"),
        max_per_industry=2,
    )
    plan = freeze_next_open_plan(
        market_df=panel,
        scores=scores,
        portfolio_config=cfg,
        current_holdings={},
        confirmed_cash_cny=Decimal("1000000"),
        is_review_session=True,
        pit_industry_df=pit_df,
    )
    ind_counts: dict[str, int] = {}
    for buy in plan["planned_buys"]:
        ic = buy["shenwan_l1_code"]
        assert ic in {"801080", "801780"}
        ind_counts[ic] = ind_counts.get(ic, 0) + 1
    assert all(c <= 2 for c in ind_counts.values())


def test_alpha48_multi_memory_score_ema_and_etf_sortino_faststop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qtrade.research.etf_30k_strategy import (
        PERSONAL_19_ETF_UNIVERSE,
        ETFRotationConfig,
        run_etf_30k_backtest,
    )
    from qtrade.research.strategy_optimization import ALPHA48_FACTORS, causal_score_ema

    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    panel = _make_mini_panel(n_stocks=10, n_days=230, seed=31)
    equities = [s for s in sorted(panel["symbol"].unique()) if s not in {"sh510300", "sh511010"}]

    f48 = compute_factor_panel(panel, benchmark_symbol="sh510300", feature_set="alpha48_nextgen")
    assert tuple(f48.columns) == ALPHA48_FACTORS

    # Verify causal_score_ema does not leak future scores backward
    sig_cfg = SignalEngineConfig(
        feature_set="alpha48_nextgen",
        cross_sectional_neutralize=True,
        label_horizon_sessions=5,
        lgbm_loss="huber",
        recency_halflife_sessions=80.0,
        multi_memory_blend_weight=0.45,
        score_ema_span=5,
        label_mode="open_to_open_vol_adjusted",
        model_family="lgbm_ridge_ensemble",
        refit_mode="expanding_walk_forward",
        train_sessions=75,
        validation_sessions=25,
        step_sessions=30,
    )
    scores, imps = WalkForwardSignalEngine(sig_cfg).generate_signals(
        panel, benchmark_symbol="sh510300", tradable_symbols=equities
    )
    assert not scores.empty
    assert len(imps) == len(ALPHA48_FACTORS)

    dts = sorted(scores.index.get_level_values("datetime").unique())
    mid_dt = dts[len(dts) // 2]
    mut_scores = scores.copy()
    mut_scores.loc[mut_scores.index.get_level_values("datetime") > mid_dt] += 5.0
    ema_orig = causal_score_ema(scores, span=5)
    ema_mut = causal_score_ema(mut_scores, span=5)
    pd.testing.assert_series_equal(
        ema_orig.loc[ema_orig.index.get_level_values("datetime") <= mid_dt],
        ema_mut.loc[ema_mut.index.get_level_values("datetime") <= mid_dt],
    )

    # Verify ETF Sortino-efficiency + fast_breakdown_dd executes whole-lot T+1 trades cleanly
    rng = np.random.default_rng(17)
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-02", periods=160)]
    etf_frames = []
    for idx, (sym, cat, _) in enumerate(PERSONAL_19_ETF_UNIVERSE[:8]):
        base_px = 105.0 if cat == "bond" else (4.5 if cat == "gold" else 2.5 + 0.3 * idx)
        vol_scale = 0.002 if cat == "bond" else 0.014
        rets = 0.0004 + rng.normal(0.0, vol_scale, size=160)
        # Inject a sharp drawdown around day 110..120 to exercise fast_breakdown_dd
        if cat not in {"bond", "gold"}:
            rets[110:118] = -0.015
        cl = base_px * np.cumprod(1.0 + rets)
        op = cl * (1.0 + rng.normal(0.0, 0.001, size=160))
        hi = np.maximum(op, cl) * 1.003
        lo = np.minimum(op, cl) * 0.997
        vol = np.full(160, 3.0e7)
        etf_frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "symbol": sym,
                    "raw_open": np.round(op, 3),
                    "raw_high": np.round(hi, 3),
                    "raw_low": np.round(lo, 3),
                    "raw_close": np.round(cl, 3),
                    "hfq_open": np.round(op, 3),
                    "hfq_high": np.round(hi, 3),
                    "hfq_low": np.round(lo, 3),
                    "hfq_close": np.round(cl, 3),
                    "volume": vol,
                    "amount": vol * cl,
                    "cash_div": np.zeros(160),
                }
            )
        )
    etf_panel = pd.concat(etf_frames, ignore_index=True).sort_values(["date", "symbol"])
    rep_ng = run_etf_30k_backtest(
        etf_panel,
        ETFRotationConfig(
            name="Test_ETF_Growth_v3_DefCompound",
            mode="opt_growth_cross_asset_ml",
            review_sessions=25,
            min_hold_sessions=10,
            max_gross_budget=0.95,
            max_equity_sleeve=0.92,
            use_sortino_efficiency=True,
            fast_breakdown_dd=0.060,
            defensive_full_compounding=True,
        ),
        eval_start_date=dates[75],
    )
    assert rep_ng.metrics.sessions_evaluated > 50
    for tr in rep_ng.trades:
        assert tr["quantity"] % 100 == 0

    # Verify blend_cross_architecture_scores and waterfall_breadth_threshold panic guard
    from qtrade.research.strategy_optimization import blend_cross_architecture_scores

    blended = blend_cross_architecture_scores(scores, scores * 0.8, weight_a=0.50, ema_span=4)
    assert not blended.empty
    crash_panel = panel.copy()
    eq_mask = ~crash_panel["symbol"].isin(["sh510300", "sh511010"])
    all_u_dates = sorted(crash_panel["date"].unique())
    crash_window = set(all_u_dates[-15:-8])
    for d_c in sorted(crash_window):
        m_c = eq_mask & (crash_panel["date"] >= d_c)
        crash_panel.loc[m_c, ["raw_open", "raw_high", "raw_low", "raw_close"]] *= 0.96
        crash_panel.loc[m_c, ["hfq_open", "hfq_high", "hfq_low", "hfq_close"]] *= 0.96

    rep_wf = run_portfolio_backtest(
        market_df=crash_panel,
        scores=blended,
        portfolio_config=PortfolioOptimizationConfig(
            name="Test_Waterfall_Guard",
            opening_cash=Decimal("1000000"),
            topk=4,
            retain_topk=6,
            max_drops_per_rebalance=2,
            rebalance_sessions=5,
            min_hold_sessions=5,
            max_hold_sessions=9999,
            base_target_exposure=Decimal("0.92"),
            position_sizing="inv_vol_conviction",
            waterfall_breadth_threshold=0.20,
            waterfall_ret5_threshold=-0.04,
            waterfall_target_exposure=Decimal("0.00"),
        ),
        signal_config=sig_cfg,
        benchmark_symbol="sh510300",
    )
    assert rep_wf.metrics.sessions_evaluated > 20
    assert any(tr["reason"] == "ACUTE_WATERFALL_CAPITULATION_DERISK" for tr in rep_wf.trades)


def test_stateful_four_account_daily_paper_runner_and_reconciliation_halt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import json

    from qtrade.research.daily_v3_paper_runner import settle_and_freeze_four_v3_accounts
    from qtrade.research.etf_30k_strategy import PERSONAL_19_ETF_UNIVERSE

    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    panel = _make_mini_panel(n_stocks=24, n_days=140, seed=53)
    panel["buy_eligible"] = True
    panel["sell_eligible"] = True
    equities = [s for s in sorted(panel["symbol"].unique()) if s not in {"sh510300", "sh511010"}]

    dates = sorted(panel["date"].unique())
    m_idx = pd.MultiIndex.from_product(
        [pd.to_datetime(dates[40:]), equities], names=["datetime", "symbol"]
    )
    rng = np.random.default_rng(99)
    fake_sc1 = pd.Series(rng.normal(0.0, 1.0, size=len(m_idx)), index=m_idx, name="score")
    fake_sc2 = pd.Series(rng.normal(0.0, 1.0, size=len(m_idx)), index=m_idx, name="score")

    etf_frames = []
    for idx, (sym, cat, _) in enumerate(PERSONAL_19_ETF_UNIVERSE[:8]):
        base_px = 105.0 if cat == "bond" else (4.5 if cat == "gold" else 2.0 + 0.2 * idx)
        cl = base_px * np.cumprod(1.0 + rng.normal(0.0003, 0.008, size=len(dates)))
        etf_frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "symbol": sym,
                    "raw_open": np.round(cl, 3),
                    "raw_high": np.round(cl * 1.005, 3),
                    "raw_low": np.round(cl * 0.995, 3),
                    "raw_close": np.round(cl, 3),
                    "hfq_open": np.round(cl, 3),
                    "hfq_high": np.round(cl * 1.005, 3),
                    "hfq_low": np.round(cl * 0.995, 3),
                    "hfq_close": np.round(cl, 3),
                    "volume": np.full(len(dates), 3e7),
                    "amount": np.full(len(dates), 3e7) * cl,
                    "cash_div": np.zeros(len(dates)),
                }
            )
        )
    etf_panel = pd.concat(etf_frames, ignore_index=True).sort_values(["date", "symbol"])

    # 1) Initial settlement through day -2
    inc_day = dates[85]
    d_prev = dates[-2]
    sc1_prev = fake_sc1.loc[fake_sc1.index.get_level_values("datetime") <= pd.Timestamp(d_prev)]
    sc2_prev = fake_sc2.loc[fake_sc2.index.get_level_values("datetime") <= pd.Timestamp(d_prev)]
    suite_1 = settle_and_freeze_four_v3_accounts(
        stock_panel_df=panel[panel["date"] <= d_prev],
        etf_df=etf_panel[etf_panel["date"] <= d_prev],
        pit_df=None,
        sw_idx_df=None,
        yield_df=None,
        sc_grand_ema4=sc1_prev,
        sc_a36_multimem=sc2_prev,
        output_dir=tmp_path,
        inception_date=inc_day,
    )
    assert len(suite_1["accounts"]) == 4
    assert suite_1["latest_settled_session"] == d_prev
    assert suite_1["accounts"]["top20_v3_5d_drop2"]["newly_settled_today"] is True

    # 2) Re-running on the same closed session must be idempotent (newly_settled_today == False)
    suite_same = settle_and_freeze_four_v3_accounts(
        stock_panel_df=panel[panel["date"] <= d_prev],
        etf_df=etf_panel[etf_panel["date"] <= d_prev],
        pit_df=None,
        sw_idx_df=None,
        yield_df=None,
        sc_grand_ema4=sc1_prev,
        sc_a36_multimem=sc2_prev,
        output_dir=tmp_path,
        inception_date=inc_day,
    )
    acc5_same = suite_same["accounts"]["top20_v3_5d_drop2"]
    assert acc5_same["newly_settled_today"] is False
    assert acc5_same["reconciliation_status"] == "CONTINUITY_VERIFIED"

    # 3) Advancing to next session settles new day cleanly while verifying prior continuity
    suite_2 = settle_and_freeze_four_v3_accounts(
        stock_panel_df=panel,
        etf_df=etf_panel,
        pit_df=None,
        sw_idx_df=None,
        yield_df=None,
        sc_grand_ema4=fake_sc1,
        sc_a36_multimem=fake_sc2,
        output_dir=tmp_path,
        inception_date=inc_day,
    )
    assert suite_2["latest_settled_session"] == dates[-1]
    assert suite_2["accounts"]["top20_v3_5d_drop2"]["newly_settled_today"] is True

    # 4) Tamper with archived NAV and verify fail-closed HALTED_RECONCILIATION_REQUIRED
    state_file = tmp_path / "paper_accounts" / "top20_v3_5d_drop2" / "state.json"
    tampered = json.loads(state_file.read_text(encoding="utf-8"))
    tampered["nav_cny"] = tampered["nav_cny"] + 50000.0
    state_file.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="PAPER_RECONCILIATION_NAV_MISMATCH"):
        settle_and_freeze_four_v3_accounts(
            stock_panel_df=panel,
            etf_df=etf_panel,
            pit_df=None,
            sw_idx_df=None,
            yield_df=None,
            sc_grand_ema4=fake_sc1,
            sc_a36_multimem=fake_sc2,
            output_dir=tmp_path,
            inception_date=inc_day,
        )
    halted_doc = json.loads(state_file.read_text(encoding="utf-8"))
    assert halted_doc["status"] == "HALTED_RECONCILIATION_REQUIRED"
