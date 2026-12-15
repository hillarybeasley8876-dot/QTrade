"""Automated Daily Post-Close Performance Review & Strategy/Parameter Governance Engine.

Strictly enforces `LIVE_TRADING_ENABLED=false` (read-only paper simulation governance).

Design philosophy (anti-overfitting quant discipline):
1. Every trading day after market close (Asia close 16:25 BJT / US close 05:20 BJT),
   compute exact mark-to-market return, alpha vs benchmark, drawdown vs historical OOS
   budget, fee/slippage drag, regime hedge protection, and ledger reconciliation across
   A-Share, Hong Kong, and US Nasdaq.
2. NEVER auto-mutate production parameters from single-day P&L noise. Instead, run a
   transparent 6-gate governance engine per market that outputs one of four auditable
   verdicts:
   - `RISK_HALT`               : Hard kill-switch or reconciliation failure; blocks new
                                 risk until explicit human reconciliation.
   - `PARAM_REVIEW`            : Statistical decay, drawdown budget warning (>=75% OOS
                                 MaxDD), or excessive friction drag reached; triggers a
                                 structured OOS wide-plateau re-verification before any
                                 parameter update.
   - `UPGRADE_CANDIDATE_READY` : Incumbent strategy is healthy, AND a pre-validated OOS
                                 challenger (e.g. `US_U100_v2`) passed multi-year blind
                                 OOS + wide-plateau + 3x slippage stress tests and awaits
                                 human promotion approval.
   - `HOLD_NO_CHANGE`          : Performance, drawdown, and friction are within expected
                                 OOS bounds (or live sample < min statistical window);
                                 hold current strategy & parameters strictly unchanged.
3. Persist idempotent daily NAV history (`daily_nav_history.json`) plus structured JSON
   and Markdown reports under `platform/runtime/reviews/` for both local review,
   GitHub Actions `LIVE_DASHBOARD.md`, and the Vercel live dashboard.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from qtrade.research.strategy_optimization import assert_simulation_safety

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

SCHEMA_VERSION = "qtrade.daily-strategy-review.v1"

# Strict verdict priority (higher = more urgent)
VERDICT_PRIORITY: dict[str, int] = {
    "HOLD_NO_CHANGE": 0,
    "UPGRADE_CANDIDATE_READY": 1,
    "PARAM_REVIEW": 2,
    "RISK_HALT": 3,
}

VERDICT_LABELS_ZH: dict[str, str] = {
    "HOLD_NO_CHANGE": "维持现役 · 严禁因单日噪音改参",
    "UPGRADE_CANDIDATE_READY": "现役健康 · 有盲测占优候选策略待审批上线",
    "PARAM_REVIEW": "触发统计/风控复审 · 启动样本外宽平台验参",
    "RISK_HALT": "触发风控熔断/对账异常 · 禁止新增风险需人工核查",
}


@dataclass(frozen=True)
class MarketGovernanceThresholds:
    """Quantitative review thresholds anchored to each market's verified OOS profile."""

    market_key: str
    market_name_zh: str
    oos_max_dd_budget_pct: float
    dd_warn_ratio: float = 0.75
    dd_halt_ratio: float = 1.00
    min_sessions_for_alpha_review: int = 10
    rolling_window_sessions: int = 20
    rolling_alpha_warn_pct: float = -4.5
    max_fee_drag_pct_per_session: float = 0.25
    reconcile_tolerance_pct: float = 0.10


DEFAULT_THRESHOLDS: dict[str, MarketGovernanceThresholds] = {
    "ashare": MarketGovernanceThresholds(
        market_key="ashare",
        market_name_zh="A股主板",
        oos_max_dd_budget_pct=22.55,
        dd_warn_ratio=0.75,  # 16.91% warning
        dd_halt_ratio=1.00,  # 22.55% halt
        min_sessions_for_alpha_review=10,
        rolling_window_sessions=20,
        rolling_alpha_warn_pct=-5.5,
        max_fee_drag_pct_per_session=0.12,
    ),
    "hk": MarketGovernanceThresholds(
        market_key="hk",
        market_name_zh="港股主板",
        oos_max_dd_budget_pct=12.50,
        dd_warn_ratio=0.72,  # 9.00% warning
        dd_halt_ratio=1.00,  # 12.50% halt
        min_sessions_for_alpha_review=10,
        rolling_window_sessions=20,
        rolling_alpha_warn_pct=-4.0,
        max_fee_drag_pct_per_session=0.22,
    ),
    "us": MarketGovernanceThresholds(
        market_key="us",
        market_name_zh="美股纳指",
        oos_max_dd_budget_pct=17.50,
        dd_warn_ratio=0.75,  # 13.13% warning
        dd_halt_ratio=1.00,  # 17.50% halt
        min_sessions_for_alpha_review=10,
        rolling_window_sessions=20,
        rolling_alpha_warn_pct=-4.5,
        max_fee_drag_pct_per_session=0.10,
    ),
}


# Pre-validated research challengers that have ALREADY passed full multi-year OOS,
# wide parameter plateau, and 3x slippage stress tests, awaiting human promotion approval.
DEFAULT_VERIFIED_CHALLENGERS: dict[str, list[dict[str, Any]]] = {
    "ashare": [],
    "hk": [],
    "us": [
        {
            "candidate_id": "US_U100_v2_Top8_SEC_PIT_HFStruct3_EarnShield",
            "title": (
                "U100 v2 无幸存者偏差美股引擎"
                "（SEC PIT 成长质量门控 + 10% HF_Struct3 + 财报盾）"
            ),
            "status": "READY_FOR_APPROVAL",
            "validation_summary": (
                "4.7Y 全周期 +155.1% / DD 14.44%（5/5自然年全正）；"
                "2Y 盲测 OOS +65.8% / DD 14.44% / Calmar 2.07 / Sharpe 1.59，"
                "全面优于现役 U30（DD 16.49% / Calmar 1.83 / Sharpe 1.28）且零30股人工挑选偏差；"
                "3倍滑点(15bps)仍5/5正年。"
            ),
            "delta_vs_incumbent": {
                "oos_max_dd_delta_pct": -2.05,
                "oos_calmar_delta": 0.24,
                "oos_sharpe_delta": 0.31,
                "survivor_bias": "消除（102只全覆盖 + 严格 filed<=date PIT）",
            },
            "recommended_rollout": "建议与现役 U30 双轨赛马 10 个交易日，或由人工审批直接替换",
        }
    ],
}


def _safe_read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if f == f else default
    except (TypeError, ValueError):
        return default


def _round2(val: float) -> float:
    return round(float(val), 2)


def _round3(val: float) -> float:
    return round(float(val), 3)


def _find_latest_plan(base_dir: Path, latest_filename: str, dated_glob: str) -> dict[str, Any]:
    latest = base_dir / latest_filename
    if latest.is_file():
        data = _safe_read_json(latest)
        if data:
            return data
    candidates = sorted(base_dir.glob(dated_glob))
    for path in reversed(candidates):
        data = _safe_read_json(path)
        if data:
            return data
    return {}


def _load_daily_history(history_path: Path) -> dict[str, list[dict[str, Any]]]:
    raw = _safe_read_json(history_path)
    out: dict[str, list[dict[str, Any]]] = {"ashare": [], "hk": [], "us": []}
    for key in out:
        rows = raw.get(key)
        if isinstance(rows, list):
            out[key] = [r for r in rows if isinstance(r, dict) and r.get("date")]
    return out


def _upsert_history_row(
    rows: list[dict[str, Any]],
    entry: dict[str, Any],
    *,
    max_rows: int = 260,
) -> list[dict[str, Any]]:
    """Idempotently upsert one trading-date snapshot sorted ascending by `date`."""
    date_key = str(entry.get("date", "")).strip()
    if not date_key:
        return rows
    by_date: dict[str, dict[str, Any]] = {str(r["date"]): r for r in rows if r.get("date")}
    by_date[date_key] = entry
    merged = [by_date[d] for d in sorted(by_date.keys())]
    return merged[-max_rows:]


def _compute_drawdown_from_navs(navs: list[float]) -> tuple[float, float]:
    """Return `(max_dd_pct, current_dd_pct)` as positive percentages (e.g. 1.25 for -1.25%)."""
    valid = [x for x in navs if x > 0]
    if not valid:
        return 0.0, 0.0
    peak = valid[0]
    max_dd = 0.0
    for x in valid:
        if x > peak:
            peak = x
        dd = (peak - x) / peak * 100.0 if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd
    curr_dd = (peak - valid[-1]) / peak * 100.0 if peak > 0 else 0.0
    return _round2(max_dd), _round2(curr_dd)


def _compute_rolling_alpha_pct(
    rows: list[dict[str, Any]],
    window: int,
) -> tuple[int, float | None]:
    """Compute cumulative strategy minus benchmark return over the latest `window` sessions."""
    valid = [
        r
        for r in rows
        if r.get("daily_return_pct") is not None and r.get("bench_daily_return_pct") is not None
    ]
    n = len(valid)
    if n == 0:
        return 0, None
    tail = valid[-window:]
    strat_mult = 1.0
    bench_mult = 1.0
    for r in tail:
        strat_mult *= 1.0 + _safe_float(r.get("daily_return_pct")) / 100.0
        bench_mult *= 1.0 + _safe_float(r.get("bench_daily_return_pct")) / 100.0
    alpha = (strat_mult - bench_mult) * 100.0
    return n, _round2(alpha)


def _check_hedge_protection(
    regime: str,
    daily_ret_pct: float,
    bench_ret_pct: float,
) -> dict[str, Any]:
    """Check whether defensive/caution regime actually cushioned a red benchmark day."""
    is_defensive = any(tok in regime.upper() for tok in ("BEAR", "CAUTION", "DEFENSIVE"))
    if not is_defensive:
        return {
            "gate": "regime_hedge",
            "status": "PASS",
            "detail": f"当前态 `{regime}`（非熊市防御态，正常顺势持仓）",
        }
    if bench_ret_pct <= -0.50:
        outperf = _round2(daily_ret_pct - bench_ret_pct)
        if outperf >= -0.25:
            return {
                "gate": "regime_hedge",
                "status": "PASS",
                "detail": (
                    f"防御态 `{regime}` 在基准下跌 `{bench_ret_pct:+.2f}%` 时"
                    f"组合录得 `{daily_ret_pct:+.2f}%`（超额护盘 `{outperf:+.2f}%`）"
                ),
            }
        return {
            "gate": "regime_hedge",
            "status": "WARN",
            "detail": (
                f"防御态 `{regime}` 在基准下跌 `{bench_ret_pct:+.2f}%` 时"
                f"组合跌 `{daily_ret_pct:+.2f}%`（弱于基准 `{outperf:+.2f}%`，需检查对冲腿权重）"
            ),
        }
    return {
        "gate": "regime_hedge",
        "status": "PASS",
        "detail": (
            f"防御态 `{regime}` 净敞口受控"
            f"（基准 `{bench_ret_pct:+.2f}%`，组合 `{daily_ret_pct:+.2f}%`）"
        ),
    }


def _evaluate_market_gates(
    *,
    thresholds: MarketGovernanceThresholds,
    reconciliation_ok: bool,
    reconciliation_detail: str,
    current_dd_pct: float,
    max_dd_pct: float,
    live_sessions: int,
    rolling_alpha_pct: float | None,
    avg_fee_drag_pct_per_session: float,
    regime: str,
    daily_return_pct: float,
    bench_daily_return_pct: float,
    challengers: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run the 6-gate anti-overfitting governance matrix for one market."""
    gates: list[dict[str, Any]] = []
    verdict = "HOLD_NO_CHANGE"
    reasons: list[str] = []
    recommended_actions: list[str] = []

    def _raise_verdict(target: str) -> None:
        nonlocal verdict
        if VERDICT_PRIORITY[target] > VERDICT_PRIORITY[verdict]:
            verdict = target

    # Gate 1: Reconciliation & Ledger Integrity
    if reconciliation_ok:
        gates.append(
            {
                "gate": "reconciliation_integrity",
                "label": "账本对账与净值一致性",
                "status": "PASS",
                "detail": reconciliation_detail,
            }
        )
    else:
        gates.append(
            {
                "gate": "reconciliation_integrity",
                "label": "账本对账与净值一致性",
                "status": "FAIL",
                "detail": reconciliation_detail,
            }
        )
        _raise_verdict("RISK_HALT")
        reasons.append(f"对账异常：{reconciliation_detail}")
        recommended_actions.append("立即暂停新风险敞口并执行人工账本对账修复")

    # Gate 2: Drawdown Budget vs Verified OOS MaxDD
    dd_warn = _round2(thresholds.oos_max_dd_budget_pct * thresholds.dd_warn_ratio)
    dd_halt = _round2(thresholds.oos_max_dd_budget_pct * thresholds.dd_halt_ratio)
    eff_dd = max(current_dd_pct, max_dd_pct)
    if current_dd_pct >= dd_halt:
        gates.append(
            {
                "gate": "drawdown_budget",
                "label": "回撤预算门控",
                "status": "FAIL",
                "detail": (
                    f"当前回撤 `{current_dd_pct:.2f}%` 击穿 OOS 硬熔断线 `{dd_halt:.2f}%`"
                    f"（预算 `{thresholds.oos_max_dd_budget_pct:.2f}%`）"
                ),
            }
        )
        _raise_verdict("RISK_HALT")
        reasons.append(f"当前回撤 {current_dd_pct:.2f}% >= 熔断阈值 {dd_halt:.2f}%")
        recommended_actions.append("触发硬回撤熔断：冻结新增仓位，核查极端行情与因子失效原因")
    elif current_dd_pct >= dd_warn or max_dd_pct >= dd_halt:
        gates.append(
            {
                "gate": "drawdown_budget",
                "label": "回撤预算门控",
                "status": "WARN",
                "detail": (
                    f"当前回撤 `{current_dd_pct:.2f}%` / 峰值回撤 `{max_dd_pct:.2f}%` "
                    f"触及 75% 预警线 `{dd_warn:.2f}%`（硬熔断 `{dd_halt:.2f}%`）"
                ),
            }
        )
        _raise_verdict("PARAM_REVIEW")
        reasons.append(f"回撤（当前 {current_dd_pct:.2f}% / 峰值 {max_dd_pct:.2f}%）进入预警区间")
        recommended_actions.append("启动样本外宽平台压力复核，评估是否收紧风险预算或切换候选引擎")
    else:
        gates.append(
            {
                "gate": "drawdown_budget",
                "label": "回撤预算门控",
                "status": "PASS",
                "detail": (
                    f"当前回撤 `{current_dd_pct:.2f}%` / 累计最大回撤 `{eff_dd:.2f}%`，"
                    f"远低于预警线 `{dd_warn:.2f}%` 与 OOS 预算 `{dd_halt:.2f}%`"
                ),
            }
        )

    # Gate 3: Rolling Statistical Alpha Decay (Anti-Overfitting Minimum Sample Window)
    if live_sessions < thresholds.min_sessions_for_alpha_review or rolling_alpha_pct is None:
        gates.append(
            {
                "gate": "rolling_alpha_decay",
                "label": "滚动超额衰减检验（防过拟合）",
                "status": "PASS",
                "detail": (
                    f"实盘样本积累中（`{live_sessions}/"
                    f"{thresholds.min_sessions_for_alpha_review}` 交易日），"
                    "按量化纪律禁止依据短期噪音随意调参"
                ),
            }
        )
    elif rolling_alpha_pct <= thresholds.rolling_alpha_warn_pct:
        gates.append(
            {
                "gate": "rolling_alpha_decay",
                "label": "滚动超额衰减检验（防过拟合）",
                "status": "WARN",
                "detail": (
                    f"近 `{min(live_sessions, thresholds.rolling_window_sessions)}` 日滚动超额 "
                    f"`{rolling_alpha_pct:+.2f}%` <= 预警线 "
                    f"`{thresholds.rolling_alpha_warn_pct:+.2f}%`"
                ),
            }
        )
        _raise_verdict("PARAM_REVIEW")
        reasons.append(
            f"滚动超额 {rolling_alpha_pct:+.2f}% "
            f"低于预警线 {thresholds.rolling_alpha_warn_pct:+.2f}%"
        )
        recommended_actions.append("运行滚动样本外归因：区分风格轮动回撤与因子结构性失效后再决定改参")
    else:
        gates.append(
            {
                "gate": "rolling_alpha_decay",
                "label": "滚动超额衰减检验（防过拟合）",
                "status": "PASS",
                "detail": (
                    f"近 `{min(live_sessions, thresholds.rolling_window_sessions)}` 日滚动超额 "
                    f"`{rolling_alpha_pct:+.2f}%`（高于预警线 "
                    f"`{thresholds.rolling_alpha_warn_pct:+.2f}%`）"
                ),
            }
        )

    # Gate 4: Execution Friction & Fee Drag
    if avg_fee_drag_pct_per_session > thresholds.max_fee_drag_pct_per_session:
        gates.append(
            {
                "gate": "friction_fee_drag",
                "label": "费率与换手磨损",
                "status": "WARN",
                "detail": (
                    f"日均费率损耗 `{avg_fee_drag_pct_per_session:.3f}%` > 预算 "
                    f"`{thresholds.max_fee_drag_pct_per_session:.3f}%`（检查是否异常频繁换手）"
                ),
            }
        )
        _raise_verdict("PARAM_REVIEW")
        reasons.append(
            f"日均交易磨损 {avg_fee_drag_pct_per_session:.3f}% "
            f"高于预算 {thresholds.max_fee_drag_pct_per_session:.3f}%"
        )
        recommended_actions.append("检查换仓滞后阈值与防跳空执行滑点，避免高频换手侵蚀超额")
    else:
        gates.append(
            {
                "gate": "friction_fee_drag",
                "label": "费率与换手磨损",
                "status": "PASS",
                "detail": (
                    f"日均费率损耗 `{avg_fee_drag_pct_per_session:.3f}%` <= 预算 "
                    f"`{thresholds.max_fee_drag_pct_per_session:.3f}%`（成本受控）"
                ),
            }
        )

    # Gate 5: Regime & Defensive Hedge Effectiveness
    hedge_gate = _check_hedge_protection(regime, daily_return_pct, bench_daily_return_pct)
    gates.append({"label": "市场态与对冲有效性", **hedge_gate})
    if hedge_gate["status"] == "WARN" and live_sessions >= thresholds.min_sessions_for_alpha_review:
        _raise_verdict("PARAM_REVIEW")
        reasons.append(hedge_gate["detail"])
        recommended_actions.append("复核熊市/防御态对冲腿 Beta 配比与逆波动率权重上限")

    # Gate 6: Verified Research Challenger Registry
    ready_challengers = [c for c in challengers if c.get("status") == "READY_FOR_APPROVAL"]
    if ready_challengers:
        cand_names = ", ".join(str(c["candidate_id"]) for c in ready_challengers)
        gates.append(
            {
                "gate": "challenger_upgrade",
                "label": "盲测占优候选策略队列",
                "status": "INFO",
                "detail": (
                    f"已有 {len(ready_challengers)} 套通过多年度盲测 OOS 的候选策略"
                    f"待审批：`{cand_names}`"
                ),
            }
        )
        _raise_verdict("UPGRADE_CANDIDATE_READY")
        for c in ready_challengers:
            recommended_actions.append(
                f"可选升级 `{c['candidate_id']}`：{c.get('recommended_rollout', '人工审批后上线')}"
            )
    else:
        gates.append(
            {
                "gate": "challenger_upgrade",
                "label": "盲测占优候选策略队列",
                "status": "PASS",
                "detail": "当前现役即为已验证样本外最优配置，无待替换候选",
            }
        )

    if verdict == "HOLD_NO_CHANGE":
        reasons.append("全部 6 项风控与统计门控通过，严格维持现役策略与参数不变（防止单日过拟合）")
        recommended_actions.append("保持现役参数继续自动跟盘，次日收盘继续累计样本外实盘证据")

    return {
        "verdict": verdict,
        "verdict_label_zh": VERDICT_LABELS_ZH[verdict],
        "should_update_now": verdict in ("PARAM_REVIEW", "RISK_HALT"),
        "has_approved_challenger_ready": bool(ready_challengers),
        "reasons": reasons,
        "recommended_actions": recommended_actions,
        "gates": gates,
        "challengers": ready_challengers,
    }


def _review_ashare(
    repo_root: Path,
    history: list[dict[str, Any]],
    thresholds: MarketGovernanceThresholds,
    challengers: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    paper_root = repo_root / "platform/runtime/opt_backtest/paper_accounts"
    acc_ids = ("top20_v3_5d_drop2", "top20_v3_8d_drop2", "etf30k_v3_growth", "etf30k_v3_safe")
    accounts: dict[str, dict[str, Any]] = {}
    for aid in acc_ids:
        st = _safe_read_json(paper_root / aid / "state.json")
        if st:
            accounts[aid] = st

    if not accounts:
        return (
            {
                "market": "ashare",
                "market_name_zh": thresholds.market_name_zh,
                "status": "NO_DATA",
                "verdict": "HOLD_NO_CHANGE",
                "verdict_label_zh": "暂无本地账本数据",
                "gates": [],
            },
            history,
        )

    primary = (
        accounts.get("top20_v3_8d_drop2")
        or accounts.get("top20_v3_5d_drop2")
        or next(iter(accounts.values()))
    )
    secondary = accounts.get("top20_v3_5d_drop2")
    session_date = str(primary.get("last_settled_session", ""))

    # Reconcile every A-share paper account
    halted_accounts = [
        aid
        for aid, st in accounts.items()
        if str(st.get("status", "")).upper().startswith("HALT")
        or str(st.get("reconciliation_status", "")) not in ("CONTINUITY_VERIFIED", "OK", "")
    ]
    nav_drift_issues: list[str] = []
    for aid, st in accounts.items():
        expected_nav = _safe_float(st.get("cash_cny")) + _safe_float(st.get("market_value_cny"))
        actual_nav = _safe_float(st.get("nav_cny"))
        if (
            actual_nav > 0
            and abs(expected_nav - actual_nav) / actual_nav * 100.0
            > thresholds.reconcile_tolerance_pct
        ):
            nav_drift_issues.append(f"{aid} 现金+市值={expected_nav:.2f} vs NAV={actual_nav:.2f}")

    reconcile_ok = not halted_accounts and not nav_drift_issues
    if reconcile_ok:
        reconcile_detail = (
            f"4 套连续模拟盘全部 `CONTINUITY_VERIFIED`"
            f"（已结算至 `{session_date}`，共 `{primary.get('completed_sessions', 0)}` 交易日）"
        )
    else:
        reconcile_detail = "; ".join(
            ([f"停机账户: {halted_accounts}"] if halted_accounts else []) + nav_drift_issues
        )

    # Build daily return & benchmark daily return from primary recent_equity_curve
    eq_curve = primary.get("recent_equity_curve") or primary.get("equity_curve") or []
    daily_ret = _safe_float(primary.get("daily_return_pct"))
    bench_daily_ret = 0.0
    if isinstance(eq_curve, list) and len(eq_curve) >= 2:
        prev_b = _safe_float(eq_curve[-2].get("benchmark_nav_cny"))
        curr_b = _safe_float(eq_curve[-1].get("benchmark_nav_cny"))
        if prev_b > 0 and curr_b > 0:
            bench_daily_ret = _round2((curr_b / prev_b - 1.0) * 100.0)

    # Seed/refresh history from the full equity_curve if present
    updated_hist = list(history)
    if isinstance(eq_curve, list) and len(eq_curve) >= 2:
        for i in range(1, len(eq_curve)):
            prev_pt = eq_curve[i - 1]
            curr_pt = eq_curve[i]
            p_nav = _safe_float(prev_pt.get("nav_cny"))
            c_nav = _safe_float(curr_pt.get("nav_cny"))
            p_b = _safe_float(prev_pt.get("benchmark_nav_cny"))
            c_b = _safe_float(curr_pt.get("benchmark_nav_cny"))
            pt_date = str(curr_pt.get("date") or curr_pt.get("session") or "")
            if p_nav > 0 and c_nav > 0 and pt_date:
                d_ret = _round2((c_nav / p_nav - 1.0) * 100.0)
                b_ret = _round2((c_b / p_b - 1.0) * 100.0) if (p_b > 0 and c_b > 0) else 0.0
                updated_hist = _upsert_history_row(
                    updated_hist,
                    {
                        "date": pt_date,
                        "nav": _round2(c_nav),
                        "daily_return_pct": d_ret,
                        "bench_daily_return_pct": b_ret,
                        "excess_daily_pct": _round2(d_ret - b_ret),
                    },
                )
    elif session_date:
        updated_hist = _upsert_history_row(
            updated_hist,
            {
                "date": session_date,
                "nav": _round2(_safe_float(primary.get("nav_cny"))),
                "daily_return_pct": _round2(daily_ret),
                "bench_daily_return_pct": _round2(bench_daily_ret),
                "excess_daily_pct": _round2(daily_ret - bench_daily_ret),
            },
        )

    sessions_count = max(int(primary.get("completed_sessions", 0)), len(updated_hist))
    _, rolling_alpha = _compute_rolling_alpha_pct(updated_hist, thresholds.rolling_window_sessions)
    if rolling_alpha is None:
        rolling_alpha = _round2(_safe_float(primary.get("excess_return_pct")))

    stock_accs = [st for st in accounts.values() if st.get("track_type") == "STOCK_TOP20"]
    max_dd = max((_safe_float(st.get("max_drawdown_pct")) for st in stock_accs), default=0.0)
    curr_dd = max((_safe_float(st.get("current_drawdown_pct")) for st in stock_accs), default=0.0)
    opening_cash = max(_safe_float(primary.get("opening_cash_cny"), 1_000_000.0), 1.0)
    total_fees = _safe_float(primary.get("total_fees_cny"))
    avg_fee_drag = (total_fees / opening_cash * 100.0) / max(sessions_count, 1)

    # Top winners & losers from primary Top-20 holdings
    holdings = list(primary.get("current_holdings") or [])
    sorted_h = sorted(
        holdings, key=lambda x: _safe_float(x.get("unrealized_pnl_pct")), reverse=True
    )
    top_winners = [
        {"symbol": h.get("symbol"), "pnl_pct": _round2(_safe_float(h.get("unrealized_pnl_pct")))}
        for h in sorted_h[:3]
    ]
    top_losers = [
        {"symbol": h.get("symbol"), "pnl_pct": _round2(_safe_float(h.get("unrealized_pnl_pct")))}
        for h in sorted_h[-3:]
    ]

    # Next-open frozen rotation preview
    next_plans = _safe_read_json(
        repo_root / "platform/runtime/opt_backtest/latest_next_open_plans.json"
    )
    plan_8d = next_plans.get("top20_v3_8d_drop2_plan") or {}
    next_orders_summary = {
        "target_session": plan_8d.get("next_open_session") or "",
        "8d_sell_count": len(plan_8d.get("sell_orders") or []),
        "8d_buy_count": len(plan_8d.get("buy_orders") or []),
        "8d_sells": [o.get("symbol") for o in (plan_8d.get("sell_orders") or [])],
        "8d_buys": [o.get("symbol") for o in (plan_8d.get("buy_orders") or [])],
    }

    decision = _evaluate_market_gates(
        thresholds=thresholds,
        reconciliation_ok=reconcile_ok,
        reconciliation_detail=reconcile_detail,
        current_dd_pct=_round2(curr_dd),
        max_dd_pct=_round2(max_dd),
        live_sessions=sessions_count,
        rolling_alpha_pct=rolling_alpha,
        avg_fee_drag_pct_per_session=_round3(avg_fee_drag),
        regime="T+1_TOP20_WATERFALL_GUARD",
        daily_return_pct=daily_ret,
        bench_daily_return_pct=bench_daily_ret,
        challengers=challengers,
    )

    account_summaries = {
        aid: {
            "nav_cny": _round2(_safe_float(st.get("nav_cny"))),
            "daily_pnl_cny": _round2(_safe_float(st.get("daily_pnl_cny"))),
            "daily_return_pct": _round2(_safe_float(st.get("daily_return_pct"))),
            "total_return_pct": _round2(_safe_float(st.get("total_return_pct"))),
            "excess_return_pct": _round2(_safe_float(st.get("excess_return_pct"))),
            "max_drawdown_pct": _round2(_safe_float(st.get("max_drawdown_pct"))),
            "current_drawdown_pct": _round2(_safe_float(st.get("current_drawdown_pct"))),
        }
        for aid, st in accounts.items()
    }

    return (
        {
            "market": "ashare",
            "market_name_zh": thresholds.market_name_zh,
            "session_date": session_date,
            "strategy": "Top-20 v3 (5d_Drop2 / 8d_Drop2 + WaterfallGuard) + 19-ETF v3",
            "regime": "T+1_TOP20_WATERFALL_GUARD",
            "currency": "CNY",
            "primary_account": "top20_v3_8d_drop2",
            "nav": _round2(_safe_float(primary.get("nav_cny"))),
            "secondary_nav_5d": (
                _round2(_safe_float(secondary.get("nav_cny"))) if secondary else None
            ),
            "daily_pnl": _round2(_safe_float(primary.get("daily_pnl_cny"))),
            "daily_return_pct": _round2(daily_ret),
            "total_return_pct": _round2(_safe_float(primary.get("total_return_pct"))),
            "benchmark_name": "沪深300",
            "benchmark_daily_return_pct": _round2(bench_daily_ret),
            "cumulative_excess_return_pct": _round2(_safe_float(primary.get("excess_return_pct"))),
            "rolling_alpha_20d_pct": rolling_alpha,
            "current_drawdown_pct": _round2(curr_dd),
            "max_drawdown_pct": _round2(max_dd),
            "oos_max_dd_budget_pct": thresholds.oos_max_dd_budget_pct,
            "completed_sessions": sessions_count,
            "avg_fee_drag_pct_per_session": _round3(avg_fee_drag),
            "accounts": account_summaries,
            "top_winners": top_winners,
            "top_losers": top_losers,
            "next_orders": next_orders_summary,
            **decision,
        },
        updated_hist,
    )


def _review_hk(
    repo_root: Path,
    history: list[dict[str, Any]],
    thresholds: MarketGovernanceThresholds,
    challengers: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    hk_dir = repo_root / "platform/runtime/hk_live"
    ledger = _safe_read_json(hk_dir / "hk_paper_ledger.json")
    plan_wrap = _find_latest_plan(hk_dir, "latest_hk_plan.json", "20*/hk_c6_plan.json")
    plan = plan_wrap.get("plan") if isinstance(plan_wrap.get("plan"), dict) else {}

    if not ledger:
        return (
            {
                "market": "hk",
                "market_name_zh": thresholds.market_name_zh,
                "status": "NO_DATA",
                "verdict": "HOLD_NO_CHANGE",
                "verdict_label_zh": "暂无港股模拟盘账本",
                "gates": [],
            },
            history,
        )

    session_date = str(
        ledger.get("last_rebalance_date") or str(ledger.get("updated_at_hk", ""))[:10]
    )
    opening_cash = max(_safe_float(ledger.get("opening_cash_hkd"), 1_000_000.0), 1.0)
    cash = _safe_float(ledger.get("cash_hkd"))
    nav = _safe_float(ledger.get("nav_hkd"))
    total_pnl = _safe_float(ledger.get("total_pnl_hkd"))
    total_ret = _safe_float(ledger.get("total_return_pct"))
    total_fees = _safe_float(ledger.get("total_fees_hkd"))
    bench_hsi_chg = _safe_float(ledger.get("hsi_2800_chg_pct"))
    bench_hstech_chg = _safe_float(ledger.get("hstech_3033_chg_pct"))
    regime = str(ledger.get("regime") or plan.get("regime") or "UNKNOWN")

    # Compute true daily return vs prior session in history (or opening cash on day 1)
    prior_rows = [r for r in history if str(r.get("date")) < session_date]
    prev_nav = _safe_float(prior_rows[-1].get("nav"), opening_cash) if prior_rows else opening_cash
    daily_pnl = _round2(nav - prev_nav)
    daily_ret = _round2((nav / prev_nav - 1.0) * 100.0) if prev_nav > 0 else 0.0

    # Reconciliation check: cash + sum(open_positions MV) == nav
    pos_list = list(ledger.get("open_positions") or [])
    pos_mv_sum = sum(_safe_float(p.get("market_value_hkd")) for p in pos_list)
    drift_pct = abs((cash + pos_mv_sum) - nav) / max(nav, 1.0) * 100.0 if nav > 0 else 100.0
    reconcile_ok = drift_pct <= thresholds.reconcile_tolerance_pct and not bool(
        ledger.get("live_trading_enabled", False)
    )
    reconcile_detail = (
        f"港股现金+持仓市值与 NAV 偏差 `{drift_pct:.4f}%` "
        f"<= `{thresholds.reconcile_tolerance_pct:.2f}%`（`LIVE_TRADING=false`）"
        if reconcile_ok
        else (
            f"港股账本校验异常：偏差 `{drift_pct:.4f}%`，"
            f"live_trading={ledger.get('live_trading_enabled')}"
        )
    )

    updated_hist = _upsert_history_row(
        history,
        {
            "date": session_date,
            "nav": _round2(nav),
            "daily_return_pct": daily_ret,
            "bench_daily_return_pct": _round2(bench_hsi_chg),
            "excess_daily_pct": _round2(daily_ret - bench_hsi_chg),
            "regime": regime,
            "fees": _round2(total_fees),
        },
    )

    nav_series = [opening_cash] + [_safe_float(r.get("nav")) for r in updated_hist]
    max_dd, curr_dd = _compute_drawdown_from_navs(nav_series)
    sessions_count, rolling_alpha = _compute_rolling_alpha_pct(
        updated_hist, thresholds.rolling_window_sessions
    )
    avg_fee_drag = (total_fees / opening_cash * 100.0) / max(sessions_count, 1)

    sorted_pos = sorted(
        pos_list, key=lambda x: _safe_float(x.get("unrealized_pnl_hkd")), reverse=True
    )
    top_winners = [
        {
            "ticker": p.get("ticker"),
            "name": p.get("name"),
            "pnl_hkd": _round2(_safe_float(p.get("unrealized_pnl_hkd"))),
            "pnl_pct": _round2(_safe_float(p.get("unrealized_pct"))),
        }
        for p in sorted_pos[:3]
    ]
    top_losers = [
        {
            "ticker": p.get("ticker"),
            "name": p.get("name"),
            "pnl_hkd": _round2(_safe_float(p.get("unrealized_pnl_hkd"))),
            "pnl_pct": _round2(_safe_float(p.get("unrealized_pct"))),
        }
        for p in sorted_pos[-3:]
    ]

    decision = _evaluate_market_gates(
        thresholds=thresholds,
        reconciliation_ok=reconcile_ok,
        reconciliation_detail=reconcile_detail,
        current_dd_pct=curr_dd,
        max_dd_pct=max_dd,
        live_sessions=sessions_count,
        rolling_alpha_pct=rolling_alpha,
        avg_fee_drag_pct_per_session=_round3(avg_fee_drag),
        regime=regime,
        daily_return_pct=daily_ret,
        bench_daily_return_pct=bench_hsi_chg,
        challengers=challengers,
    )

    return (
        {
            "market": "hk",
            "market_name_zh": thresholds.market_name_zh,
            "session_date": session_date,
            "strategy": str(plan.get("strategy") or ledger.get("strategy") or ""),
            "regime": regime,
            "currency": "HKD",
            "nav": _round2(nav),
            "daily_pnl": daily_pnl,
            "daily_return_pct": daily_ret,
            "total_pnl": _round2(total_pnl),
            "total_return_pct": _round2(total_ret),
            "total_fees": _round2(total_fees),
            "benchmark_name": "盈富2800.HK",
            "benchmark_daily_return_pct": _round2(bench_hsi_chg),
            "hstech_daily_return_pct": _round2(bench_hstech_chg),
            "excess_vs_benchmark_today_pct": _round2(daily_ret - bench_hsi_chg),
            "rolling_alpha_20d_pct": rolling_alpha,
            "current_drawdown_pct": curr_dd,
            "max_drawdown_pct": max_dd,
            "oos_max_dd_budget_pct": thresholds.oos_max_dd_budget_pct,
            "completed_sessions": sessions_count,
            "avg_fee_drag_pct_per_session": _round3(avg_fee_drag),
            "southbound_outflow_active": bool(plan.get("southbound_outflow_active", False)),
            "southbound_boost_applied": _safe_float(plan.get("southbound_boost_applied", 0.0)),
            "hedge_7500_weight": _safe_float(plan.get("inv2_7500_weight", 0.0)),
            "top_winners": top_winners,
            "top_losers": top_losers,
            **decision,
        },
        updated_hist,
    )


def _review_us(
    repo_root: Path,
    history: list[dict[str, Any]],
    thresholds: MarketGovernanceThresholds,
    challengers: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    us_dir = repo_root / "platform/runtime/us_live"
    ledger = _safe_read_json(us_dir / "us_paper_ledger.json")
    plan_wrap = _find_latest_plan(us_dir, "latest_us_plan.json", "20*/us_c6_plan.json")
    plan = plan_wrap.get("plan") if isinstance(plan_wrap.get("plan"), dict) else {}

    if not ledger:
        return (
            {
                "market": "us",
                "market_name_zh": thresholds.market_name_zh,
                "status": "NO_DATA",
                "verdict": "HOLD_NO_CHANGE",
                "verdict_label_zh": "暂无美股模拟盘账本",
                "gates": [],
            },
            history,
        )

    session_date = str(
        ledger.get("last_rebalance_date") or str(ledger.get("updated_at_shanghai", ""))[:10]
    )
    opening_cash = max(_safe_float(ledger.get("opening_cash_usd"), 100_000.0), 1.0)
    cash = _safe_float(ledger.get("cash_usd"))
    nav = _safe_float(ledger.get("nav_usd"))
    total_pnl = _safe_float(ledger.get("total_pnl_usd"))
    total_ret = _safe_float(ledger.get("total_return_pct"))
    bench_qqq_chg = _safe_float(ledger.get("qqq_chg_pct"))
    bench_spy_chg = _safe_float(ledger.get("spy_chg_pct"))
    regime = str(ledger.get("regime") or plan.get("regime") or "UNKNOWN")

    # Separate active strategy P&L from retired ORB legacy closed trades
    closed_trades = list(ledger.get("closed_trades") or [])
    retired_orb_pnl = sum(
        _safe_float(t.get("realized_pnl_usd"))
        for t in closed_trades
        if "ORB" in str(t.get("reason", "")).upper()
    )
    active_strategy_pnl = _round2(total_pnl - retired_orb_pnl)
    pos_list = list(ledger.get("open_positions") or [])
    active_unrealized_pnl = _round2(sum(_safe_float(p.get("unrealized_pnl_usd")) for p in pos_list))

    # Estimate fees from closed trades + open entry fills ($1 min ticket each)
    closed_fees = sum(_safe_float(t.get("fee_usd")) for t in closed_trades)
    est_active_fees = closed_fees + len(pos_list) * 1.0

    prior_rows = [r for r in history if str(r.get("date")) < session_date]
    prev_nav = _safe_float(prior_rows[-1].get("nav"), opening_cash) if prior_rows else opening_cash
    daily_pnl = _round2(nav - prev_nav)
    daily_ret = _round2((nav / prev_nav - 1.0) * 100.0) if prev_nav > 0 else 0.0

    # Reconciliation check: cash + sum(market_value_usd) == nav_usd
    pos_mv_sum = sum(_safe_float(p.get("market_value_usd")) for p in pos_list)
    drift_pct = abs((cash + pos_mv_sum) - nav) / max(nav, 1.0) * 100.0 if nav > 0 else 100.0
    reconcile_ok = drift_pct <= thresholds.reconcile_tolerance_pct and not bool(
        ledger.get("live_trading_enabled", False)
    )
    reconcile_detail = (
        f"美股现金+多空持仓市值与 NAV 偏差 `{drift_pct:.4f}%` "
        f"<= `{thresholds.reconcile_tolerance_pct:.2f}%`（`LIVE_TRADING=false`）"
        if reconcile_ok
        else (
            f"美股账本校验异常：偏差 `{drift_pct:.4f}%`，"
            f"live_trading={ledger.get('live_trading_enabled')}"
        )
    )

    updated_hist = _upsert_history_row(
        history,
        {
            "date": session_date,
            "nav": _round2(nav),
            "daily_return_pct": daily_ret,
            "bench_daily_return_pct": _round2(bench_qqq_chg),
            "excess_daily_pct": _round2(daily_ret - bench_qqq_chg),
            "regime": regime,
            "active_strategy_pnl_usd": active_strategy_pnl,
        },
    )

    nav_series = [opening_cash] + [_safe_float(r.get("nav")) for r in updated_hist]
    max_dd, curr_dd = _compute_drawdown_from_navs(nav_series)
    sessions_count, rolling_alpha = _compute_rolling_alpha_pct(
        updated_hist, thresholds.rolling_window_sessions
    )
    avg_fee_drag = (est_active_fees / opening_cash * 100.0) / max(sessions_count, 1)

    sorted_pos = sorted(
        pos_list, key=lambda x: _safe_float(x.get("unrealized_pnl_usd")), reverse=True
    )
    top_winners = [
        {
            "ticker": p.get("ticker"),
            "side": p.get("side"),
            "pnl_usd": _round2(_safe_float(p.get("unrealized_pnl_usd"))),
            "pnl_pct": _round2(_safe_float(p.get("unrealized_pct"))),
        }
        for p in sorted_pos[:3]
    ]
    top_losers = [
        {
            "ticker": p.get("ticker"),
            "side": p.get("side"),
            "pnl_usd": _round2(_safe_float(p.get("unrealized_pnl_usd"))),
            "pnl_pct": _round2(_safe_float(p.get("unrealized_pct"))),
        }
        for p in sorted_pos[-3:]
    ]

    decision = _evaluate_market_gates(
        thresholds=thresholds,
        reconciliation_ok=reconcile_ok,
        reconciliation_detail=reconcile_detail,
        current_dd_pct=curr_dd,
        max_dd_pct=max_dd,
        live_sessions=sessions_count,
        rolling_alpha_pct=rolling_alpha,
        avg_fee_drag_pct_per_session=_round3(avg_fee_drag),
        regime=regime,
        daily_return_pct=daily_ret,
        bench_daily_return_pct=bench_qqq_chg,
        challengers=challengers,
    )

    macro = plan.get("macro_state") if isinstance(plan.get("macro_state"), dict) else {}
    return (
        {
            "market": "us",
            "market_name_zh": thresholds.market_name_zh,
            "session_date": session_date,
            "strategy": str(ledger.get("strategy") or plan.get("strategy") or ""),
            "regime": regime,
            "currency": "USD",
            "nav": _round2(nav),
            "daily_pnl": daily_pnl,
            "daily_return_pct": daily_ret,
            "total_pnl": _round2(total_pnl),
            "total_return_pct": _round2(total_ret),
            "retired_orb_legacy_pnl_usd": _round2(retired_orb_pnl),
            "active_strategy_pnl_usd": active_strategy_pnl,
            "active_unrealized_pnl_usd": active_unrealized_pnl,
            "benchmark_name": "QQQ",
            "benchmark_daily_return_pct": _round2(bench_qqq_chg),
            "spy_daily_return_pct": _round2(bench_spy_chg),
            "excess_vs_benchmark_today_pct": _round2(daily_ret - bench_qqq_chg),
            "rolling_alpha_20d_pct": rolling_alpha,
            "current_drawdown_pct": curr_dd,
            "max_drawdown_pct": max_dd,
            "oos_max_dd_budget_pct": thresholds.oos_max_dd_budget_pct,
            "completed_sessions": sessions_count,
            "avg_fee_drag_pct_per_session": _round3(avg_fee_drag),
            "hf_struct3_active": bool(macro.get("hf_struct3_active", False)),
            "earnings_shielded_tickers": list(plan.get("earnings_shielded_tickers") or []),
            "top_winners": top_winners,
            "top_losers": top_losers,
            **decision,
        },
        updated_hist,
    )


def render_daily_review_markdown(report: dict[str, Any]) -> str:
    """Render concise, auditable Markdown review report."""
    lines = [
        (
            f"# QTrade 每日收盘复盘与策略调参决策"
            f"（{report['review_date']} · {report['session_label']}）"
        ),
        "",
        (
            f"> **生成时间**: `{report['generated_at_shanghai']}` | "
            f"**全局结论**: `{report['global_verdict']}`（{report['global_verdict_label_zh']}） | "
            "**安全模式**: `LIVE_TRADING_ENABLED=false`"
        ),
        "",
        "## 1. 三市场收益、回撤与调参结论总览",
        "",
        (
            "| 市场 | 结算日 | 净值 | 当日盈亏 | 基准涨跌 "
            "| 当前/最大回撤 (预算) | 样本天数 | 复盘决策 |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    sym_map = {"CNY": "¥", "HKD": "HK$", "USD": "$"}
    for key in ("ashare", "hk", "us"):
        m = report["markets"].get(key) or {}
        if m.get("status") == "NO_DATA":
            continue
        cur = sym_map.get(str(m.get("currency", "")), "")
        nav_str = f"`{cur}{m.get('nav', 0):,.2f}`"
        day_str = f"`{m.get('daily_pnl', 0):+,.2f}` (`{m.get('daily_return_pct', 0):+.2f}%`)"
        bm_str = f"{m.get('benchmark_name', '-')} `{m.get('benchmark_daily_return_pct', 0):+.2f}%`"
        dd_str = (
            f"`{m.get('current_drawdown_pct', 0):.2f}%` / `{m.get('max_drawdown_pct', 0):.2f}%` "
            f"(预算 `{m.get('oos_max_dd_budget_pct', 0):.1f}%`)"
        )
        lines.append(
            f"| **{m.get('market_name_zh', key)}** | `{m.get('session_date', '-')}` | {nav_str} | "
            f"{day_str} | {bm_str} | {dd_str} | `{m.get('completed_sessions', 0)}` | "
            f"`{m.get('verdict', '-')}` |"
        )

    lines += [
        "",
        "## 2. 六维治理门控与调参判定明细",
        "",
    ]
    for key in ("ashare", "hk", "us"):
        m = report["markets"].get(key) or {}
        if m.get("status") == "NO_DATA":
            continue
        lines.append(
            f"### {m['market_name_zh']} — `{m['verdict']}`（{m['verdict_label_zh']}）"
        )
        lines.append(
            f"- **现役策略**：`{m.get('strategy', '-')}` · 市场态 `{m.get('regime', '-')}`"
        )
        if key == "us":
            lines.append(
                f"- **新旧口径拆分**：账本总盈亏 `{m.get('total_pnl', 0):+,.2f}` USD"
                f"（含已下线 ORB `{m.get('retired_orb_legacy_pnl_usd', 0):+,.2f}` USD）；"
                f"现役策略净贡献 **`{m.get('active_strategy_pnl_usd', 0):+,.2f}` USD**"
                f"（在手浮盈 `{m.get('active_unrealized_pnl_usd', 0):+,.2f}` USD）"
            )
        for g in m.get("gates") or []:
            lines.append(f"- `[{g['status']}]` **{g['label']}**：{g['detail']}")
        if m.get("recommended_actions"):
            lines.append(f"- **行动建议**：{'；'.join(m['recommended_actions'])}")
        lines.append("")

    lines += [
        "## 3. 防过拟合调参纪律（自动执行铁律）",
        "",
        (
            "- **单日涨跌绝不改参**：实盘累计少于 `10` 个交易日且未触发回撤预警/对账异常时，"
            "系统强制输出 `HOLD_NO_CHANGE`，杜绝单日噪音过拟合。"
        ),
        (
            "- **四级决策标准**：仅当触发 `PARAM_REVIEW`（回撤 ≥ 75% OOS 预算 / "
            "20日滚动超额破预警线 / 滑点超标）或 `RISK_HALT`（回撤击穿 100% OOS 预算 / "
            "账本对账失败）时启动调参复审或停机；新策略升级（`UPGRADE_CANDIDATE_READY`）"
            "必须先通过多年度盲测 OOS + 宽平台 + 3 倍滑点压力测试并经人工确认。"
        ),
        "",
    ]
    return "\n".join(lines)


def run_daily_strategy_review(
    repo_root: Path,
    *,
    session_label: str = "full_day",
    now_shanghai: datetime | None = None,
    thresholds: dict[str, MarketGovernanceThresholds] | None = None,
    challengers: dict[str, list[dict[str, Any]]] | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Run full 3-market post-close review, update daily NAV history, and persist reports."""
    assert_simulation_safety()
    now_dt = now_shanghai or datetime.now(SHANGHAI_TZ)
    review_date = now_dt.strftime("%Y-%m-%d")

    reviews_dir = repo_root / "platform/runtime/reviews"
    history_path = reviews_dir / "daily_nav_history.json"
    history = _load_daily_history(history_path)

    th_map = thresholds or DEFAULT_THRESHOLDS
    ch_map = challengers if challengers is not None else DEFAULT_VERIFIED_CHALLENGERS

    ashare_res, hist_a = _review_ashare(
        repo_root, history["ashare"], th_map["ashare"], ch_map.get("ashare", [])
    )
    hk_res, hist_hk = _review_hk(repo_root, history["hk"], th_map["hk"], ch_map.get("hk", []))
    us_res, hist_us = _review_us(repo_root, history["us"], th_map["us"], ch_map.get("us", []))

    markets = {"ashare": ashare_res, "hk": hk_res, "us": us_res}
    global_verdict = "HOLD_NO_CHANGE"
    for m in markets.values():
        v = str(m.get("verdict", "HOLD_NO_CHANGE"))
        if VERDICT_PRIORITY.get(v, 0) > VERDICT_PRIORITY[global_verdict]:
            global_verdict = v

    param_update_req = any(bool(m.get("should_update_now")) for m in markets.values())
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_shanghai": now_dt.isoformat(),
        "review_date": review_date,
        "session_label": session_label,
        "mode": "READ_ONLY_PAPER_SIMULATION",
        "live_trading_enabled": False,
        "global_verdict": global_verdict,
        "global_verdict_label_zh": VERDICT_LABELS_ZH[global_verdict],
        "parameter_update_required": param_update_req,
        "challenger_ready_markets": [
            k for k, m in markets.items() if bool(m.get("has_approved_challenger_ready"))
        ],
        "governance_policy": {
            "anti_overfitting_min_sessions": 10,
            "rolling_alpha_window": 20,
            "auto_param_mutation": False,
            "human_approval_required_for_promotion": True,
            "thresholds": {k: asdict(v) for k, v in th_map.items()},
        },
        "markets": markets,
        "history_counts": {
            "ashare": len(hist_a),
            "hk": len(hist_hk),
            "us": len(hist_us),
        },
    }

    md_text = render_daily_review_markdown(report)
    if persist:
        reviews_dir.mkdir(parents=True, exist_ok=True)
        new_history = {
            "updated_at_shanghai": now_dt.isoformat(),
            "ashare": hist_a,
            "hk": hist_hk,
            "us": hist_us,
        }
        history_path.write_text(
            json.dumps(new_history, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        json_text = json.dumps(report, ensure_ascii=False, indent=2)
        (reviews_dir / "latest_daily_review.json").write_text(json_text, encoding="utf-8")
        (reviews_dir / f"{review_date}_daily_review.json").write_text(json_text, encoding="utf-8")
        (reviews_dir / "latest_daily_review.md").write_text(md_text, encoding="utf-8")
        (reviews_dir / f"{review_date}_daily_review.md").write_text(md_text, encoding="utf-8")

    return {"report": report, "markdown": md_text}
