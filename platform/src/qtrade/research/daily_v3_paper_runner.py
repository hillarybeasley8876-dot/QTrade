"""Stateful continuous 4-account daily PAPER simulation runner for QTrade v3 strategies.

Maintains 4 isolated simulated accounts with fail-closed historical continuity reconciliation:
1. `top20_v3_5d_drop2` (1,000,000 CNY): v3 GrandEnsemble EMA4 + WaterfallGuard (`5天一换2只`)
2. `top20_v3_8d_drop2` (1,000,000 CNY): v3 Alpha36 MultiMem + WaterfallGuard (`8天一换2只`)
3. `etf30k_v3_growth`  (30,000 CNY):    Opt2 Growth v3 Defensive-Compounding + SortinoFastStop
4. `etf30k_v3_safe`    (30,000 CNY):    Opt1 Safe Macro-Enriched (`<10%` MaxDD Risk Gate)

All simulated executions strictly traverse `TradingService -> RiskEngine -> OrderManager ->
PaperGateway` and `SellabilityLedger` (T+1), enforcing `LIVE_TRADING_ENABLED=false`.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from qtrade.research.etf_30k_strategy import (
    ETF_CATEGORY_MAP,
    ETFRotationConfig,
    _compute_etf_features,
    compute_etf_target_weights,
    run_etf_30k_backtest,
)
from qtrade.research.gcs_object_store import GCSResearchStore
from qtrade.research.strategy_optimization import (
    PortfolioBacktestReport,
    PortfolioOptimizationConfig,
    SignalEngineConfig,
    assert_simulation_safety,
    freeze_next_open_plan,
    run_portfolio_backtest,
)


def _sha256_json(payload: Any) -> str:
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _verify_prior_ledger_continuity(
    *,
    account_id: str,
    prior_state: dict[str, Any] | None,
    report: PortfolioBacktestReport,
    inception_date: str,
    force_reconcile: bool,
) -> str:
    """Fail closed if historical NAV or prior fills diverge from archived state.json."""
    if prior_state is None or force_reconcile:
        return "INITIALIZED_OR_EXPLICITLY_RECONCILED"
    if prior_state.get("status") == "HALTED_RECONCILIATION_REQUIRED":
        raise RuntimeError(
            f"PAPER_ACCOUNT_HALTED:{account_id} requires explicit --force-reconcile human recovery"
        )
    if str(prior_state.get("inception_date")) != inception_date:
        raise ValueError(
            f"PAPER_INCEPTION_MISMATCH:{account_id}:expected={prior_state.get('inception_date')},"
            f"got={inception_date}"
        )
    prev_last = str(prior_state.get("last_settled_session") or "")
    if not prev_last:
        return "INITIALIZED"
    curve_by_day = {str(r["date"]): float(r["nav_cny"]) for r in report.equity_curve}
    if prev_last not in curve_by_day:
        raise ValueError(f"PAPER_MISSING_PRIOR_SESSION:{account_id}:{prev_last}")
    expected_nav = float(prior_state["nav_cny"])
    replay_nav = curve_by_day[prev_last]
    if abs(replay_nav - expected_nav) > 1.0:
        raise ValueError(
            f"PAPER_RECONCILIATION_NAV_MISMATCH:{account_id}:session={prev_last}:"
            f"archived={expected_nav},replayed={replay_nav}"
        )
    prior_trades_cnt = int(prior_state.get("total_trades", 0))
    replayed_prior_trades = sum(1 for t in report.trades if str(t["date"]) <= prev_last)
    if replayed_prior_trades != prior_trades_cnt:
        raise ValueError(
            f"PAPER_RECONCILIATION_TRADE_COUNT_MISMATCH:{account_id}:session={prev_last}:"
            f"archived={prior_trades_cnt},replayed={replayed_prior_trades}"
        )
    return "CONTINUITY_VERIFIED"


def build_stateful_etf_next_open_plan(
    *,
    etf_df: pd.DataFrame,
    cfg: ETFRotationConfig,
    final_state: dict[str, Any],
    current_nav_cny: float,
    macro_yield_df: pd.DataFrame | None = None,
    sw_l1_index_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute exact stateful T+1 morning delta orders for a live 30k 19-ETF PAPER account."""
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
    next_step = int(final_state["next_step_num"])
    pos_map = {str(p["symbol"]): p for p in final_state["positions"]}
    active_held = set(pos_map.keys())

    broken_eq: set[str] = set()
    if cfg.fast_breakdown_dd is not None and next_step % 5 == 0 and active_held:
        dd_h_df = feats.get("dd_high20")
        ma40_df = feats.get("ma40")
        if isinstance(dd_h_df, pd.DataFrame) and isinstance(ma40_df, pd.DataFrame):
            for h_sym in active_held:
                if (
                    ETF_CATEGORY_MAP.get(h_sym) in {"broad", "style", "sector"}
                    and int(pos_map[h_sym]["held_sessions"]) >= cfg.min_hold_sessions
                ):
                    dd20_v = float(dd_h_df.iloc[last_idx].get(h_sym, 0.0))
                    px_v = float(tr_close_p.iloc[last_idx].get(h_sym, 0.0))
                    m40_v = float(ma40_df.iloc[last_idx].get(h_sym, 0.0))
                    if dd20_v >= cfg.fast_breakdown_dd and px_v < m40_v * 0.99:
                        broken_eq.add(h_sym)

    is_review_tomorrow = (
        bool(final_state["next_is_scheduled_review"])
        or bool(broken_eq)
        or bool(final_state.get("pending_t1_followup"))
    )
    steps_to_next_review = (cfg.review_sessions - (next_step % cfg.review_sessions)) % (
        cfg.review_sessions
    )

    target_weights = compute_etf_target_weights(
        cfg=cfg,
        day_idx=last_idx,
        tr_close_p=tr_close_p,
        raw_close_p=raw_close_p,
        feats=feats,
        current_nav=current_nav_cny,
        current_holdings=active_held - broken_eq,
    )

    planned_sells: list[dict[str, Any]] = []
    planned_buys: list[dict[str, Any]] = []
    target_allocations: list[dict[str, Any]] = []
    slip_f = cfg.slippage_bps / 10000.0

    desired_units: dict[str, int] = {}
    for sym, w in sorted(target_weights.items(), key=lambda x: -x[1]):
        px = float(raw_close_p.iloc[last_idx][sym])
        if not (math.isfinite(px) and px > 0):
            continue
        plan_px = px * (1.0 + slip_f)
        budget = current_nav_cny * w
        est_fee = max(budget * float(cfg.commission_rate), float(cfg.minimum_commission))
        lots = max(0, int((budget - est_fee) // (plan_px * 100.0)) * 100)
        if lots > 0:
            desired_units[sym] = lots
        target_allocations.append(
            {
                "symbol": sym,
                "category": ETF_CATEGORY_MAP.get(sym, "etf"),
                "target_weight": w,
                "reference_close": round(px, 4),
                "target_units": lots,
                "target_notional_cny": round(lots * px, 2),
            }
        )

    if is_review_tomorrow:
        for sym in sorted(set(pos_map) | set(desired_units)):
            cur_q = int(pos_map[sym]["quantity"]) if sym in pos_map else 0
            des_q = desired_units.get(sym, 0)
            px = float(raw_close_p.iloc[last_idx][sym])
            if des_q < cur_q:
                held_d = int(pos_map[sym]["held_sessions"])
                if des_q == 0 and held_d < cfg.min_hold_sessions:
                    continue
                diff_q = ((cur_q - des_q) // 100) * 100
                if des_q > 0 and diff_q * px < float(cfg.min_resize_cny):
                    continue
                if diff_q >= 100:
                    planned_sells.append(
                        {
                            "symbol": sym,
                            "category": ETF_CATEGORY_MAP.get(sym, "etf"),
                            "side": "SELL",
                            "quantity": diff_q,
                            "reference_close": round(px, 4),
                            "estimated_notional_cny": round(diff_q * px, 2),
                            "reason": (
                                "FAST_BREAKDOWN_STOP"
                                if sym in broken_eq
                                else "ETF_SCHEDULED_ROTATION"
                            ),
                        }
                    )
            elif des_q > cur_q:
                diff_q = ((des_q - cur_q) // 100) * 100
                if cur_q > 0 and diff_q * px < float(cfg.min_resize_cny):
                    continue
                if diff_q >= 100:
                    planned_buys.append(
                        {
                            "symbol": sym,
                            "category": ETF_CATEGORY_MAP.get(sym, "etf"),
                            "side": "BUY",
                            "planned_quantity": diff_q,
                            "reference_close": round(px, 4),
                            "estimated_notional_cny": round(diff_q * px, 2),
                        }
                    )

    plan_doc = {
        "schema_version": "qtrade.etf-30k-stateful-next-open-plan.v1",
        "strategy_name": cfg.name,
        "signal_session": sig_day,
        "execution_rule": "NEXT_TRADING_SESSION_OPEN_PRICE",
        "is_review_tomorrow": is_review_tomorrow,
        "sessions_until_scheduled_review": int(steps_to_next_review),
        "fast_breakdown_triggered_symbols": sorted(broken_eq),
        "current_nav_cny": round(current_nav_cny, 2),
        "planned_sells": planned_sells,
        "planned_buys": planned_buys,
        "target_allocations": target_allocations,
        "live_trading_enabled": False,
        "external_order_transmission": False,
    }
    plan_doc["plan_sha256"] = _sha256_json(plan_doc)
    return plan_doc


def settle_and_freeze_four_v3_accounts(
    *,
    stock_panel_df: pd.DataFrame,
    etf_df: pd.DataFrame,
    pit_df: pd.DataFrame | None,
    sw_idx_df: pd.DataFrame | None,
    yield_df: pd.DataFrame | None,
    sc_grand_ema4: pd.Series,
    sc_a36_multimem: pd.Series,
    output_dir: Path,
    store: GCSResearchStore | None = None,
    inception_date: str = "2026-11-02",
    force_reconcile: bool = False,
) -> dict[str, Any]:
    """Settle all 4 continuous v3 PAPER accounts through latest closed session & freeze T+1."""
    assert_simulation_safety()
    accounts_root = output_dir / "paper_accounts"
    accounts_root.mkdir(parents=True, exist_ok=True)

    # Slice stock market panel with 60-day warmup prior to inception_date for causal breadth/vol20
    warmup_start = (pd.Timestamp(inception_date) - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
    stock_sub = stock_panel_df[stock_panel_df["date"] >= warmup_start].copy()

    all_stock_dates = sorted(stock_sub["date"].unique().tolist())
    inc_candidates = [d for d in all_stock_dates if d >= inception_date]
    if len(inc_candidates) < 2:
        raise ValueError(f"PAPER_INSUFFICIENT_SESSIONS_SINCE_INCEPTION:{inception_date}")
    first_exec_date = inc_candidates[0]
    first_exec_idx = all_stock_dates.index(first_exec_date)
    signal_start_ts = pd.Timestamp(all_stock_dates[max(0, first_exec_idx - 1)])

    sc_5d = sc_grand_ema4.loc[sc_grand_ema4.index.get_level_values("datetime") >= signal_start_ts]
    sc_8d = sc_a36_multimem.loc[
        sc_a36_multimem.index.get_level_values("datetime") >= signal_start_ts
    ]

    cfg_5d = PortfolioOptimizationConfig(
        name="Top20_100w_v3_GrandEnsemble_5d_Drop2",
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
    cfg_8d = PortfolioOptimizationConfig(
        name="Top20_100w_v3_Alpha36MM_8d_Drop2",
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
    etf_growth_cfg = ETFRotationConfig(
        name="Personal_30k_19ETF_v3_Growth_DefCompound",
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
    etf_safe_cfg = ETFRotationConfig(
        name="Personal_30k_19ETF_Safe_Under10DD",
        mode="opt_safe_cross_asset_vol_target",
        opening_cash=Decimal("30000"),
        review_sessions=10,
        min_hold_sessions=5,
        min_resize_cny=Decimal("3000"),
        max_equity_sleeve=0.28,
    )
    dummy_sig = SignalEngineConfig(feature_set="alpha48_nextgen")

    account_Payloads: dict[str, dict[str, Any]] = {}

    # 1 & 2: Settle Stock Top-20 Accounts
    for acc_id, disp_name, p_cfg, sc_stream in [
        (
            "top20_v3_5d_drop2",
            "100w 主板 Top-20 v3「5天一换2只」模拟账户",
            cfg_5d,
            sc_5d,
        ),
        (
            "top20_v3_8d_drop2",
            "100w 主板 Top-20 v3「8天一换2只」高收益模拟账户",
            cfg_8d,
            sc_8d,
        ),
    ]:
        state_path = accounts_root / acc_id / "state.json"
        prior_state = (
            json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else None
        )
        rep = run_portfolio_backtest(
            market_df=stock_sub,
            scores=sc_stream,
            portfolio_config=p_cfg,
            signal_config=dummy_sig,
            benchmark_symbol="sh510300",
            pit_industry_df=pit_df,
        )
        try:
            recon_status = _verify_prior_ledger_continuity(
                account_id=acc_id,
                prior_state=prior_state,
                report=rep,
                inception_date=inception_date,
                force_reconcile=force_reconcile,
            )
        except Exception as exc:
            if prior_state is not None:
                halted = {
                    **prior_state,
                    "status": "HALTED_RECONCILIATION_REQUIRED",
                    "halt_reason": str(exc),
                }
                _atomic_write_json(state_path, halted)
            raise

        assert rep.final_account_state is not None
        fs = rep.final_account_state
        last_curve = rep.equity_curve[-1]
        prev_nav = (
            float(rep.equity_curve[-2]["nav_cny"])
            if len(rep.equity_curve) >= 2
            else float(p_cfg.opening_cash)
        )
        last_day = str(last_curve["date"])
        prev_settled = str(prior_state.get("last_settled_session")) if prior_state else None
        is_new_session = prev_settled != last_day

        holdings_for_freeze = {
            str(p["symbol"]): {
                "quantity": int(p["quantity"]),
                "held_sessions": int(p["held_sessions"]),
            }
            for p in fs["positions"]
        }
        next_step = int(fs["next_step_num"])
        steps_to_rev = (p_cfg.rebalance_sessions - (next_step % p_cfg.rebalance_sessions)) % (
            p_cfg.rebalance_sessions
        )
        do_review_tomorrow = bool(fs["next_is_scheduled_review"]) or bool(
            fs["pending_replenishment"]
        )
        next_plan = freeze_next_open_plan(
            market_df=stock_sub,
            scores=sc_stream,
            portfolio_config=p_cfg,
            current_holdings=holdings_for_freeze,
            confirmed_cash_cny=Decimal(str(fs["cash_cny"])),
            is_review_session=do_review_tomorrow,
            pit_industry_df=pit_df,
        )
        next_plan["is_review_tomorrow"] = do_review_tomorrow
        next_plan["sessions_until_scheduled_review"] = int(steps_to_rev)

        todays_fills = [t for t in rep.trades if str(t["date"]) == last_day]
        nav_now = float(last_curve["nav_cny"])
        open_c = float(p_cfg.opening_cash)
        state_doc: dict[str, Any] = {
            "schema_version": "qtrade.daily-v3-paper-account.v1",
            "account_id": acc_id,
            "display_name": disp_name,
            "track_type": "STOCK_TOP20",
            "status": "ACTIVE_PAPER",
            "reconciliation_status": recon_status,
            "inception_date": inception_date,
            "first_executed_session": str(rep.equity_curve[0]["date"]),
            "last_settled_session": last_day,
            "newly_settled_today": is_new_session,
            "completed_sessions": len(rep.equity_curve),
            "opening_cash_cny": open_c,
            "cash_cny": round(float(fs["cash_cny"]), 2),
            "market_value_cny": round(nav_now - float(fs["cash_cny"]), 2),
            "nav_cny": round(nav_now, 2),
            "net_profit_cny": round(nav_now - open_c, 2),
            "total_return_pct": round((nav_now / open_c - 1.0) * 100.0, 2),
            "benchmark_return_pct": round(rep.metrics.benchmark_return * 100.0, 2),
            "excess_return_pct": round(rep.metrics.excess_return_net * 100.0, 2),
            "daily_pnl_cny": round(nav_now - prev_nav, 2),
            "daily_return_pct": round((nav_now / max(prev_nav, 1.0) - 1.0) * 100.0, 2),
            "max_drawdown_pct": round(rep.metrics.max_drawdown * 100.0, 2),
            "current_drawdown_pct": round(float(last_curve["drawdown"]) * 100.0, 2),
            "total_fees_cny": rep.metrics.total_fees_cny,
            "total_trades": rep.metrics.trade_count,
            "holdings_count": len(fs["positions"]),
            "current_holdings": fs["positions"],
            "todays_simulated_fills": todays_fills,
            "next_open_frozen_plan": next_plan,
            "recent_equity_curve": rep.equity_curve[-15:],
            "live_trading_enabled": False,
            "broker_orders_enabled": False,
        }
        state_doc["state_sha256"] = _sha256_json(state_doc)
        _atomic_write_json(state_path, state_doc)
        if store is not None:
            store.save_frozen_plan(f"paper_{acc_id}", last_day, next_plan)
        account_Payloads[acc_id] = state_doc

    # 3 & 4: Settle 30,000 CNY 19-ETF Accounts
    for acc_id, disp_name, e_cfg in [
        ("etf30k_v3_growth", "3w 19-ETF v3 进取高收益模拟账户", etf_growth_cfg),
        ("etf30k_v3_safe", "3w 19-ETF 稳健低回撤 (<10% DD) 模拟账户", etf_safe_cfg),
    ]:
        state_path = accounts_root / acc_id / "state.json"
        prior_state = (
            json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else None
        )
        rep_e = run_etf_30k_backtest(
            etf_df,
            e_cfg,
            eval_start_date=inception_date,
            macro_yield_df=yield_df,
            sw_l1_index_df=sw_idx_df,
        )
        try:
            recon_status = _verify_prior_ledger_continuity(
                account_id=acc_id,
                prior_state=prior_state,
                report=rep_e,
                inception_date=inception_date,
                force_reconcile=force_reconcile,
            )
        except Exception as exc:
            if prior_state is not None:
                halted = {
                    **prior_state,
                    "status": "HALTED_RECONCILIATION_REQUIRED",
                    "halt_reason": str(exc),
                }
                _atomic_write_json(state_path, halted)
            raise

        assert rep_e.final_account_state is not None
        fs_e = rep_e.final_account_state
        last_c_e = rep_e.equity_curve[-1]
        prev_nav_e = (
            float(rep_e.equity_curve[-2]["nav_cny"])
            if len(rep_e.equity_curve) >= 2
            else float(e_cfg.opening_cash)
        )
        last_day_e = str(last_c_e["date"])
        prev_settled_e = str(prior_state.get("last_settled_session")) if prior_state else None
        is_new_e = prev_settled_e != last_day_e
        nav_e = float(last_c_e["nav_cny"])
        open_e = float(e_cfg.opening_cash)

        next_etf_plan = build_stateful_etf_next_open_plan(
            etf_df=etf_df,
            cfg=e_cfg,
            final_state=fs_e,
            current_nav_cny=nav_e,
            macro_yield_df=yield_df,
            sw_l1_index_df=sw_idx_df,
        )
        todays_fills_e = [t for t in rep_e.trades if str(t["date"]) == last_day_e]
        state_doc_e: dict[str, Any] = {
            "schema_version": "qtrade.daily-v3-paper-account.v1",
            "account_id": acc_id,
            "display_name": disp_name,
            "track_type": "ETF_30K",
            "status": "ACTIVE_PAPER",
            "reconciliation_status": recon_status,
            "inception_date": inception_date,
            "first_executed_session": str(rep_e.equity_curve[0]["date"]),
            "last_settled_session": last_day_e,
            "newly_settled_today": is_new_e,
            "completed_sessions": len(rep_e.equity_curve),
            "opening_cash_cny": open_e,
            "cash_cny": round(float(fs_e["cash_cny"]), 2),
            "market_value_cny": round(nav_e - float(fs_e["cash_cny"]), 2),
            "nav_cny": round(nav_e, 2),
            "net_profit_cny": round(nav_e - open_e, 2),
            "total_return_pct": round((nav_e / open_e - 1.0) * 100.0, 2),
            "benchmark_return_pct": round(rep_e.metrics.benchmark_return * 100.0, 2),
            "excess_return_pct": round(rep_e.metrics.excess_return_net * 100.0, 2),
            "daily_pnl_cny": round(nav_e - prev_nav_e, 2),
            "daily_return_pct": round((nav_e / max(prev_nav_e, 1.0) - 1.0) * 100.0, 2),
            "max_drawdown_pct": round(rep_e.metrics.max_drawdown * 100.0, 2),
            "current_drawdown_pct": round(float(last_c_e["drawdown"]) * 100.0, 2),
            "total_fees_cny": rep_e.metrics.total_fees_cny,
            "total_trades": rep_e.metrics.trade_count,
            "holdings_count": len(fs_e["positions"]),
            "current_holdings": fs_e["positions"],
            "todays_simulated_fills": todays_fills_e,
            "next_open_frozen_plan": next_etf_plan,
            "recent_equity_curve": rep_e.equity_curve[-15:],
            "live_trading_enabled": False,
            "broker_orders_enabled": False,
        }
        state_doc_e["state_sha256"] = _sha256_json(state_doc_e)
        _atomic_write_json(state_path, state_doc_e)
        if store is not None:
            store.save_frozen_plan(f"paper_{acc_id}", last_day_e, next_etf_plan)
        account_Payloads[acc_id] = state_doc_e

    consolidated = {
        "schema_version": "qtrade.daily-v3-paper-suite.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "inception_date": inception_date,
        "latest_settled_session": account_Payloads["top20_v3_5d_drop2"]["last_settled_session"],
        "live_trading_enabled": False,
        "broker_orders_enabled": False,
        "accounts": account_Payloads,
    }
    consolidated["suite_sha256"] = _sha256_json(consolidated)
    suite_json_path = output_dir / "daily_v3_paper_accounts_status.json"
    _atomic_write_json(suite_json_path, consolidated)

    md_text = render_daily_paper_markdown_digest(consolidated)
    md_path = output_dir / "daily_v3_paper_daily_report.md"
    md_path.write_text(md_text, encoding="utf-8")
    return consolidated


def render_daily_paper_markdown_digest(suite: dict[str, Any]) -> str:
    """Render concise Chinese Markdown daily digest for the 4 simulated accounts."""
    sess = suite["latest_settled_session"]
    inc = suite["inception_date"]
    hdr = (
        "| 账户名称 | 最新净值 (元) | 可用现金 (元) | 当日盈亏 (元 / %) | "
        "建账以来净收益 | 同期沪深300 | 超额收益 | 最大回撤 | 持仓数 | 今日成交笔数 |"
    )
    lines = [
        f"# QTrade 每日自动模拟盘结算日报（结算交易日：`{sess}`）",
        "",
        (
            f"- **连续建账起点**：`{inc}` | "
            "**实盘开关**：`LIVE_TRADING_ENABLED=false`（100% 模拟盘 T+1 台账）"
        ),
        "",
        "## 一、四套独立模拟盘账户净值与当日盈亏总览",
        "",
        hdr,
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for acc in suite["accounts"].values():
        dpnl = f"{acc['daily_pnl_cny']:+,.2f} ({acc['daily_return_pct']:+.2f}%)"
        bm_s = f"{acc['benchmark_return_pct']:+.2f}%"
        lines.append(
            f"| **{acc['display_name']}** | {acc['nav_cny']:,.2f} | {acc['cash_cny']:,.2f} | "
            f"{dpnl} | **{acc['total_return_pct']:+.2f}%** | {bm_s} | "
            f"**{acc['excess_return_pct']:+.2f}%** | {acc['max_drawdown_pct']:.2f}% | "
            f"{acc['holdings_count']} | {len(acc['todays_simulated_fills'])} |"
        )

    lines.extend(["", "## 二、各账户今日模拟成交与下一交易日（T+1 早盘开盘）冻结计划", ""])
    for acc in suite["accounts"].values():
        plan = acc["next_open_frozen_plan"]
        is_rev = plan.get("is_review_tomorrow", False)
        rem_d = plan.get("sessions_until_scheduled_review", 0)
        lines.append(f"### {acc['display_name']}（`{acc['account_id']}`）")
        fills = acc["todays_simulated_fills"]
        if fills:
            fill_strs = [
                (
                    f"`{f['side']} {f['symbol']}` {f['quantity']}股/份 "
                    f"@ {f['price']} (费用 {f['fee_cny']:.2f}元)"
                )
                for f in fills
            ]
            lines.append(f"- **今日（`{sess}`）早盘模拟成交**：" + "；".join(fill_strs))
        else:
            lines.append(f"- **今日（`{sess}`）早盘模拟成交**：无调仓交易（锁仓持有观察）")

        top_pos = acc["current_holdings"][:6]
        pos_strs = [
            f"`{p['symbol']}`({p['quantity']}股/份, 市值 {p['market_value_cny']:,.0f}元, "
            f"浮盈 {p['unrealized_pnl_pct']:+.2f}%, 已持{p['held_sessions']}日)"
            for p in top_pos
        ]
        more_sfx = (
            f" 等共 {len(acc['current_holdings'])} 只"
            if len(acc["current_holdings"]) > 6
            else ""
        )
        lines.append(
            "- **当前主要持仓**："
            + ("、".join(pos_strs) + more_sfx if pos_strs else "空仓现金")
        )

        sells = plan.get("planned_sells", [])
        buys = plan.get("planned_buys", [])
        if is_rev and (sells or buys):
            s_txt = (
                "、".join(
                    f"`SELL {s['symbol']}`({s['quantity']}股/份, 昨收{s['reference_close']})"
                    for s in sells
                )
                or "无卖出"
            )
            b_txt = (
                "、".join(
                    (
                        f"`BUY {b['symbol']}`({b['planned_quantity']}股/份, "
                        f"昨收{b['reference_close']})"
                    )
                    for b in buys
                )
                or "无买入（待T+1回款次日补仓）"
            )
            lines.append(
                "- **下一交易日 T+1 开盘冻结委托（调仓/补仓触发）**："
                f"卖出：{s_txt} ｜ 买入：{b_txt}"
            )
        else:
            lines.append(
                "- **下一交易日 T+1 开盘冻结委托**：非调仓窗口，继续持有现有仓位"
                f"（距下次例行复核还有 `{rem_d}` 个交易日）"
            )
        lines.append("")

    return "\n".join(lines)
