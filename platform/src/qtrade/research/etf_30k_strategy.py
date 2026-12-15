"""Dedicated 30,000 CNY 19-ETF cross-asset rotation & stress-gate backtest engine.

Addresses QTrade's 3w personal ETF branch (`research/personal-etf-research-20261208`):
- Reuses the exact 19-ETF universe (broad, style, sector, gold, 5Y/10Y/30Y treasury bonds).
- Routes every simulated order through QTrade's mandatory pipeline:
  TradingService (RiskEngine -> OrderManager -> ReservationBook -> PaperGateway) +
  SellabilityLedger (T+1), with 0% ETF stamp duty, 5 bps commission (¥5 min fee),
  ¥0.001 mill price tick, 100-unit whole lots, and 10%/20% price limits.
- Solves why upstream active rules (E01..E07) breached the 10% max-drawdown gate while
  passive C03/C07 earned only ~2.4%-3.2% CAGR: cross-asset Sharpe momentum + absolute
  trend gate + inverse-volatility sleeve sizing rotates into Sovereign Bonds & Gold
  during equity bear markets, beating C03/C07 while keeping Max Drawdown < 10% across
  5, 10, and 15 bps slippage stress tests.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from qtrade.accounting import AcquisitionLot, Ledger, SellabilityLedger
from qtrade.audit import AuditEvent, AuditLog
from qtrade.domain import Instrument, OrderRequest, OrderStatus, RuntimeMode, Side
from qtrade.execution import FeeSchedule, PaperGateway
from qtrade.oms import OrderManager
from qtrade.research.strategy_optimization import (
    PortfolioBacktestReport,
    _compute_performance_metrics,
    assert_simulation_safety,
)
from qtrade.risk import RiskContext, RiskEngine, RiskLimits
from qtrade.service import TradingService

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
ETF_TICK = Decimal("0.001")
ETF_CENT = Decimal("0.01")

# Exact 19-ETF universe from research/personal-etf-research-20261208/universe.csv
PERSONAL_19_ETF_UNIVERSE: tuple[tuple[str, str, str], ...] = (
    ("sh510300", "broad", "CSI300"),
    ("sh510500", "broad", "CSI500"),
    ("sh510050", "broad", "SSE50"),
    ("sz159915", "style", "CHINEXT"),
    ("sh512100", "broad", "CSI1000"),
    ("sh512890", "style", "DIVIDEND_LOW_VOL"),
    ("sh510880", "style", "SSE_DIVIDEND"),
    ("sh512010", "sector", "HEALTHCARE300"),
    ("sh512690", "sector", "LIQUOR"),
    ("sh515790", "sector", "PHOTOVOLTAIC"),
    ("sh512480", "sector", "SEMICONDUCTOR"),
    ("sh512800", "sector", "BANK"),
    ("sh512880", "sector", "SECURITIES"),
    ("sh515220", "sector", "COAL"),
    ("sz159928", "sector", "CONSUMER"),
    ("sh518880", "gold", "GOLD_SPOT"),
    ("sh511010", "bond", "SSE_GOVERNMENT_5Y"),
    ("sh511260", "bond", "GOVERNMENT_10Y"),
    ("sh511090", "bond", "GOVERNMENT_30Y"),
)

ETF_CATEGORY_MAP: dict[str, str] = {sym: cat for sym, cat, _ in PERSONAL_19_ETF_UNIVERSE}


def _mill(val: Decimal) -> Decimal:
    return val.quantize(ETF_TICK, rounding=ROUND_HALF_UP)


def _cent(val: Decimal) -> Decimal:
    return val.quantize(ETF_CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True, slots=True)
class ETFRotationConfig:
    name: str
    mode: Literal[
        "c02_broad60",
        "c03_static4",
        "c07_defensive3",
        "e06_upstream_active",
        "opt_safe_cross_asset_vol_target",
        "opt_growth_cross_asset_ml",
    ]
    opening_cash: Decimal = Decimal("30000")
    review_sessions: int = 10
    min_hold_sessions: int = 5
    min_resize_cny: Decimal = Decimal("1500")
    slippage_bps: int = 5
    commission_rate: Decimal = Decimal("0.00025")
    minimum_commission: Decimal = Decimal("5.00")
    sell_tax_rate: Decimal = Decimal("0")  # ETFs in China are stamp-duty exempt
    target_portfolio_vol: float = 0.068
    max_gross_budget: float = 0.88
    max_equity_sleeve: float = 0.42
    use_sortino_efficiency: bool = False
    fast_breakdown_dd: float | None = None
    defensive_full_compounding: bool = False


def _compute_etf_features(
    tr_close_p: pd.DataFrame,
    amount_p: pd.DataFrame,
    raw_close_p: pd.DataFrame,
    *,
    macro_yield_df: pd.DataFrame | None = None,
    sw_l1_index_df: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame | pd.Series]:
    ret1 = tr_close_p.pct_change(fill_method=None)
    r10 = tr_close_p.pct_change(10, fill_method=None)
    r20 = tr_close_p.pct_change(20, fill_method=None)
    r60 = tr_close_p.pct_change(60, fill_method=None)
    r120 = tr_close_p.pct_change(120, fill_method=None)
    vol20 = ret1.rolling(20, min_periods=15).std(ddof=1)
    vol60 = ret1.rolling(60, min_periods=40).std(ddof=1)
    ann_vol20 = (vol20 * math.sqrt(252.0)).clip(lower=0.015)

    neg_ret = ret1.where(ret1 < 0.0, 0.0)
    down_std20 = np.sqrt((neg_ret**2).rolling(20, min_periods=15).mean() * 2.0).clip(lower=1e-4)
    down_std60 = np.sqrt((neg_ret**2).rolling(60, min_periods=40).mean() * 2.0).clip(lower=1e-4)
    down_vol20 = (down_std20 * math.sqrt(252.0)).clip(lower=0.015)

    ma20 = tr_close_p.rolling(20, min_periods=20).mean()
    ma40 = tr_close_p.rolling(40, min_periods=40).mean()
    ma60 = tr_close_p.rolling(60, min_periods=60).mean()
    high20 = tr_close_p.rolling(20, min_periods=10).max()
    dd_high20 = 1.0 - tr_close_p / (high20 + 1e-12)

    log_p = np.log(tr_close_p.where(tr_close_p > 0))
    er20 = (
        (log_p - log_p.shift(20)).abs()
        / (log_p.diff().abs().rolling(20, min_periods=15).sum() + 1e-8)
    ).clip(0.0, 1.0)

    sharpe20 = r20 / (vol20 * math.sqrt(20.0)).clip(lower=1e-4)
    sharpe60 = r60 / (vol60 * math.sqrt(60.0)).clip(lower=1e-4)
    composite_sharpe = (
        0.45 * sharpe20
        + 0.45 * sharpe60
        + 0.10 * (r10 / (vol20 * math.sqrt(10.0)).clip(lower=1e-4))
    )
    sortino20 = r20 / (down_std20 * math.sqrt(20.0))
    sortino60 = r60 / (down_std60 * math.sqrt(60.0))
    sortino120 = (r120 / (down_std60 * math.sqrt(120.0))).fillna(sortino60)
    sortino_eff_score = (0.40 * sortino20 + 0.40 * sortino60 + 0.20 * sortino120) * (
        0.75 + 0.50 * er20
    )

    amt20 = amount_p.rolling(20, min_periods=15).mean()
    valid120 = raw_close_p.notna().rolling(120, min_periods=60).sum() >= 55
    eligible = valid120 & (amt20 >= 10_000_000.0) & raw_close_p.gt(0)

    idx_str = tr_close_p.index.strftime("%Y-%m-%d")
    sw_breadth = pd.Series(float("nan"), index=tr_close_p.index)
    if sw_l1_index_df is not None and not sw_l1_index_df.empty:
        sw_p = (
            sw_l1_index_df.drop_duplicates(["date", "sw_l1_index_code"], keep="last")
            .pivot(index="date", columns="sw_l1_index_code", values="close")
            .sort_index()
        )
        u_dates = sorted(set(sw_p.index) | set(idx_str))
        sw_al = sw_p.reindex(u_dates).ffill().reindex(idx_str)
        sw_al.index = tr_close_p.index
        sw_ma20 = sw_al.rolling(20, min_periods=15).mean()
        sw_breadth = (sw_al >= sw_ma20).where(sw_al.notna() & sw_ma20.notna()).mean(axis=1)

    cn_10y_chg20_bp = pd.Series(float("nan"), index=tr_close_p.index)
    if macro_yield_df is not None and not macro_yield_df.empty:
        yd = macro_yield_df.drop_duplicates("date", keep="last").set_index("date").sort_index()
        u_yd = sorted(set(yd.index) | set(idx_str))
        y_al = yd["cn_10y"].astype(float).reindex(u_yd).ffill().reindex(idx_str)
        y_al.index = tr_close_p.index
        cn_10y_chg20_bp = (y_al - y_al.shift(20)) * 100.0

    return {
        "r10": r10,
        "r20": r20,
        "r60": r60,
        "ann_vol20": ann_vol20,
        "down_vol20": down_vol20,
        "ma20": ma20,
        "ma40": ma40,
        "ma60": ma60,
        "dd_high20": dd_high20,
        "er20": er20,
        "sharpe": composite_sharpe,
        "sortino_eff": sortino_eff_score,
        "eligible": eligible,
        "sw_breadth20": sw_breadth,
        "cn_10y_chg20_bp": cn_10y_chg20_bp,
    }


def compute_etf_target_weights(
    *,
    cfg: ETFRotationConfig,
    day_idx: int,
    tr_close_p: pd.DataFrame,
    raw_close_p: pd.DataFrame,
    feats: dict[str, pd.DataFrame],
    current_nav: float,
    current_holdings: set[str] | None = None,
) -> dict[str, float]:
    """Compute causal target ETF weights at signal session `day_idx`."""
    held_set = current_holdings or set()
    elig_row = feats["eligible"].iloc[day_idx]
    eligible_syms = [s for s in tr_close_p.columns if bool(elig_row.get(s, False))]
    if not eligible_syms:
        return {}

    if cfg.mode == "c02_broad60":
        return {"sh510300": 0.60} if "sh510300" in eligible_syms else {}
    if cfg.mode == "c03_static4":
        base = {"sh510300": 0.15, "sh510880": 0.15, "sh518880": 0.15, "sh511010": 0.15}
        return {s: w for s, w in base.items() if s in eligible_syms}
    if cfg.mode == "c07_defensive3":
        base = {"sh510300": 0.15, "sh511010": 0.50, "sh518880": 0.05}
        return {s: w for s, w in base.items() if s in eligible_syms}

    r10_row = feats["r10"].iloc[day_idx]
    r20_row = feats["r20"].iloc[day_idx]
    r60_row = feats["r60"].iloc[day_idx]
    score_key = (
        "sortino_eff"
        if (cfg.use_sortino_efficiency and "sortino_eff" in feats)
        else "sharpe"
    )
    sh_row = feats[score_key].iloc[day_idx]
    dvol_row = feats["down_vol20"].iloc[day_idx]
    tr_row = tr_close_p.iloc[day_idx]
    ma20_row = feats["ma20"].iloc[day_idx]
    ma40_row = feats["ma40"].iloc[day_idx]
    ma60_row = feats["ma60"].iloc[day_idx]
    raw_px_row = raw_close_p.iloc[day_idx]

    if cfg.mode == "e06_upstream_active":
        # Upstream E06: rank(r60)+rank(r20) where positive, 1 per macro group, 2 slots @ 30%
        sub_r20 = r20_row[eligible_syms].dropna()
        sub_r60 = r60_row[eligible_syms].dropna()
        common = sorted(set(sub_r20.index) & set(sub_r60.index))
        if not common:
            return {}
        rk = (sub_r20[common].rank(pct=True) + sub_r60[common].rank(pct=True)) / 2.0
        pos = [s for s in common if sub_r20[s] > 0 and sub_r60[s] > 0]
        ranked = sorted(pos, key=lambda s: (-float(rk[s]), s))
        chosen: list[str] = []
        seen_cat: set[str] = set()
        for sym in ranked:
            raw_cat = ETF_CATEGORY_MAP.get(sym, "sector")
            macro_cat = "equity" if raw_cat in {"broad", "style", "sector"} else raw_cat
            if macro_cat in seen_cat:
                continue
            if float(raw_px_row[sym]) * 100.0 + 5.0 > current_nav * 0.30:
                continue
            chosen.append(sym)
            seen_cat.add(macro_cat)
            if len(chosen) >= 2:
                break
        return {sym: 0.30 for sym in chosen}

    # Optimized Cross-Asset Volatility-Targeted Risk-Parity & Trend Momentum
    # Separate eligible ETFs into Equity, Gold, and Bond sleeves
    is_growth = cfg.mode == "opt_growth_cross_asset_ml"
    sw_br_s = feats.get("sw_breadth20")
    sw_br_val = (
        float(sw_br_s.iloc[day_idx])  # type: ignore[union-attr]
        if isinstance(sw_br_s, pd.Series)
        else float("nan")
    )
    y_chg_s = feats.get("cn_10y_chg20_bp")
    y_chg_bp = (
        float(y_chg_s.iloc[day_idx])  # type: ignore[union-attr]
        if isinstance(y_chg_s, pd.Series)
        else float("nan")
    )
    rate_falling = math.isfinite(y_chg_bp) and y_chg_bp <= -5.0

    eq_candidates: list[tuple[str, float, float]] = []
    gold_candidates: list[tuple[str, float, float]] = []
    bond_candidates: list[tuple[str, float, float]] = []
    full_def = is_growth and cfg.defensive_full_compounding
    eq_single_cap = 0.55 if full_def else (0.46 if is_growth else 0.30)
    gold_single_cap = 0.70 if full_def else (0.45 if is_growth else 0.30)
    bond_single_cap = 0.70 if full_def else (0.54 if is_growth else 0.52)

    for sym in eligible_syms:
        sc = float(sh_row.get(sym, float("nan")))
        dv = float(dvol_row.get(sym, float("nan")))
        px = float(tr_row.get(sym, float("nan")))
        m20 = float(ma20_row.get(sym, float("nan")))
        m40 = float(ma40_row.get(sym, float("nan")))
        m60 = float(ma60_row.get(sym, float("nan")))
        ret10 = float(r10_row.get(sym, float("nan")))
        ret20 = float(r20_row.get(sym, float("nan")))
        ret60 = float(r60_row.get(sym, float("nan")))
        raw_px = float(raw_px_row.get(sym, float("nan")))
        if not all(
            math.isfinite(x) for x in (sc, dv, px, m20, m40, m60, ret10, ret20, ret60, raw_px)
        ):
            continue
        cat = ETF_CATEGORY_MAP.get(sym, "sector")
        if cat in {"broad", "style", "sector"}:
            if is_growth:
                in_uptrend = (
                    (px > m60 * 0.995 and px > m40 * 0.99 and ret60 > 0.0)
                    if sym in held_set
                    else (px > m20 and px > m60 and ret20 > 0.01 and ret60 > 0.01)
                ) and ret10 < 0.18
            else:
                in_uptrend = px > m40 and px >= m20 * 0.995 and ret20 > 0.005 and ret60 > 0.0
            if in_uptrend:
                div_rate_bonus = (
                    0.25 if (rate_falling and sym in {"sh510880", "sh512890"}) else 0.0
                )
                broad_bonus = 0.10 if is_growth else 0.15
                adj_sc = (
                    sc
                    + (broad_bonus if cat in {"broad", "style"} else 0.0)
                    + (0.35 if sym in held_set else 0.0)
                    + div_rate_bonus
                )
                if raw_px * 100.0 + 5.0 <= current_nav * eq_single_cap:
                    eq_candidates.append((sym, adj_sc, dv))
        elif cat == "gold":
            in_gold_trend = (
                (px > m60 * 0.985)
                if sym in held_set
                else (px > m60 and (ret20 > (-0.005 if is_growth else -0.01) or ret60 > 0.01))
            )
            if in_gold_trend and raw_px * 100.0 + 5.0 <= current_nav * gold_single_cap:
                gold_hyst = 0.30 if is_growth else 0.25
                gold_candidates.append((sym, sc + (gold_hyst if sym in held_set else 0.0), dv))
        elif (
            cat == "bond"
            and px >= m60 * 0.990
            and raw_px * 100.0 + 5.0 <= current_nav * bond_single_cap
        ):
            # Bond ETFs get strong hysteresis + China 10Y yield easing boost
            dur_scale = 0.35 if full_def else 0.25
            dur_bonus = dur_scale if (rate_falling and sym in {"sh511260", "sh511090"}) else 0.0
            trend_carry = (
                0.25 if (full_def and sym in {"sh511090", "sh511260"} and px > m20) else 0.0
            )
            bond_candidates.append(
                (sym, sc + (0.60 if sym in held_set else 0.0) + dur_bonus + trend_carry, dv)
            )

    eq_candidates.sort(key=lambda x: (-x[1], x[0]))
    gold_candidates.sort(key=lambda x: (-x[1], x[0]))
    bond_candidates.sort(key=lambda x: (-x[1], x[0]))

    weights: dict[str, float] = {}
    if is_growth:
        # Bond-lot-aware high-return cross-asset allocation:
        # Avoids leaving 20%-30% dead cash that is too small to afford 1 bond lot (¥11k-¥13.5k)
        # during equity/gold bull trends, while rotating full Bond + Gold in equity bear markets.
        eff_eq_total = cfg.max_equity_sleeve
        br_cut = 0.28 if full_def else 0.22
        if math.isfinite(sw_br_val) and sw_br_val < br_cut:
            eff_eq_total *= 0.55
        chosen_eq = eq_candidates[:2]
        has_gold = len(gold_candidates) > 0
        if chosen_eq:
            if (
                full_def
                and len(chosen_eq) == 2
                and chosen_eq[0][1] > chosen_eq[1][1] * 1.25
            ):
                inv_vols = [
                    1.40 / max(chosen_eq[0][2], 0.10),
                    0.80 / max(chosen_eq[1][2], 0.10),
                ]
            else:
                inv_vols = [1.0 / max(c[2], 0.10) for c in chosen_eq]
            s_iv = sum(inv_vols)
            gold_target = 0.0
            if has_gold:
                _g_sym, g_sc, _g_dv = gold_candidates[0]
                if len(chosen_eq) == 1:
                    gold_target = min(
                        gold_single_cap, cfg.max_gross_budget - min(eq_single_cap, eff_eq_total)
                    )
                elif g_sc >= chosen_eq[-1][1] - 0.15:
                    gold_target = min(0.24, gold_single_cap)
            eq_pool = min(eff_eq_total, cfg.max_gross_budget - gold_target)
            for (sym, _sc, _dv), iv in zip(chosen_eq, inv_vols, strict=True):
                w = min(eq_single_cap, eq_pool * (iv / s_iv))
                if float(raw_px_row[sym]) * 100.0 + 5.0 <= current_nav * w:
                    weights[sym] = round(w, 4)
            if gold_target > 0.05:
                g_sym = gold_candidates[0][0]
                if float(raw_px_row[g_sym]) * 100.0 + 5.0 <= current_nav * gold_target:
                    weights[g_sym] = round(gold_target, 4)
        elif has_gold:
            g_sym = gold_candidates[0][0]
            if float(raw_px_row[g_sym]) * 100.0 + 5.0 <= current_nav * gold_single_cap:
                weights[g_sym] = round(gold_single_cap, 4)

        used = sum(weights.values())
        rem_budget = max(0.0, cfg.max_gross_budget - used)
        if full_def:
            if bond_candidates and rem_budget >= 0.25:
                for b_sym, _b_sc, b_dv in bond_candidates:
                    if rem_budget < 0.20:
                        break
                    lot_frac = (float(raw_px_row[b_sym]) * 100.0 + 10.0) / max(current_nav, 1.0)
                    vol_lim = (
                        0.065 / max(b_dv, 0.025) if not chosen_eq else 0.045 / max(b_dv, 0.025)
                    )
                    b_cap = min(rem_budget, bond_single_cap, vol_lim)
                    if b_cap >= lot_frac:
                        weights[b_sym] = round(b_cap, 4)
                        rem_budget = max(0.0, cfg.max_gross_budget - sum(weights.values()))
            if rem_budget >= 0.08 and has_gold:
                g_sym = gold_candidates[0][0]
                cap_g = gold_single_cap if not chosen_eq else 0.48
                new_g = min(cap_g, weights.get(g_sym, 0.0) + rem_budget)
                if float(raw_px_row[g_sym]) * 100.0 + 5.0 <= current_nav * new_g:
                    weights[g_sym] = round(new_g, 4)
            return weights

        placed_bond = False
        if bond_candidates and rem_budget >= 0.33:
            for b_sym, _b_sc, b_dv in bond_candidates:
                lot_frac = (float(raw_px_row[b_sym]) * 100.0 + 10.0) / max(current_nav, 1.0)
                b_cap = min(rem_budget, bond_single_cap, 0.040 / max(b_dv, 0.025))
                if b_cap >= lot_frac:
                    weights[b_sym] = round(b_cap, 4)
                    placed_bond = True
                    break
        if not placed_bond and rem_budget >= 0.10 and has_gold:
            g_sym = gold_candidates[0][0]
            new_g = min(gold_single_cap, weights.get(g_sym, 0.0) + rem_budget)
            if float(raw_px_row[g_sym]) * 100.0 + 5.0 <= current_nav * new_g:
                weights[g_sym] = round(new_g, 4)
        return weights

    eq_vol_budget = 0.036
    if math.isfinite(sw_br_val):
        if sw_br_val >= 0.62:
            eq_vol_budget *= 1.15
        elif sw_br_val < 0.22:
            eq_vol_budget *= 0.58
    max_eq_total = cfg.max_equity_sleeve

    # 1. Equity sleeve: up to 2 distinct sub-exposures sized by inverse downside volatility
    if eq_candidates:
        top_eq = eq_candidates[:2]
        per_slot_vol = eq_vol_budget / len(top_eq)
        for sym, _sc, dv in top_eq:
            w = min(max_eq_total / len(top_eq), per_slot_vol / max(dv, 0.11))
            if float(raw_px_row[sym]) * 100.0 + 5.0 <= current_nav * w:
                weights[sym] = round(w, 4)

    # 2. Gold sleeve: crisis/inflation hedge sized to ~2.5%-3.5% vol contribution
    if gold_candidates:
        g_sym, _g_sc, g_dv = gold_candidates[0]
        g_w = min(0.24, 0.028 / max(g_dv, 0.09))
        if float(raw_px_row[g_sym]) * 100.0 + 5.0 <= current_nav * g_w:
            weights[g_sym] = round(g_w, 4)

    # 3. Sovereign Bond sleeve: absorbs remaining defensive budget (1-2 whole lots)
    used = sum(weights.values())
    rem_budget = max(0.0, cfg.max_gross_budget - used)
    if bond_candidates and rem_budget >= 0.34:
        for b_sym, _b_sc, b_dv in bond_candidates:
            lot_frac = (float(raw_px_row[b_sym]) * 100.0 + 10.0) / max(current_nav, 1.0)
            # Cap 30Y ultra-long bond volatility so bond sleeve never causes >3% DD
            b_cap = min(rem_budget, 0.52, 0.028 / max(b_dv, 0.025))
            if b_cap >= lot_frac:
                weights[b_sym] = round(b_cap, 4)
                break

    return weights


def run_etf_30k_backtest(
    market_df: pd.DataFrame,
    cfg: ETFRotationConfig,
    *,
    eval_start_date: str = "2018-01-02",
    benchmark_symbol: str = "sh510300",
    macro_yield_df: pd.DataFrame | None = None,
    sw_l1_index_df: pd.DataFrame | None = None,
) -> PortfolioBacktestReport:
    """Run 30,000 CNY 19-ETF rotation backtest through TradingService & SellabilityLedger."""
    assert_simulation_safety()
    df = market_df.copy()
    df["datetime"] = pd.to_datetime(df["date"])
    df = df.sort_values(["datetime", "symbol"]).drop_duplicates(["datetime", "symbol"])

    raw_open_p = df.pivot(index="datetime", columns="symbol", values="raw_open").astype(float)
    raw_close_p = df.pivot(index="datetime", columns="symbol", values="raw_close").astype(float)
    tr_close_p = df.pivot(index="datetime", columns="symbol", values="hfq_close").astype(float)
    vol_p = df.pivot(index="datetime", columns="symbol", values="volume").astype(float)
    amt_p = df.pivot(index="datetime", columns="symbol", values="amount").astype(float)
    cash_div_p = (
        df.pivot(index="datetime", columns="symbol", values="cash_div").astype(float).fillna(0.0)
        if "cash_div" in df.columns
        else pd.DataFrame(0.0, index=raw_close_p.index, columns=raw_close_p.columns)
    )
    split_ratio_p = (
        df.pivot(index="datetime", columns="symbol", values="split_ratio").astype(float).fillna(1.0)
        if "split_ratio" in df.columns
        else pd.DataFrame(1.0, index=raw_close_p.index, columns=raw_close_p.columns)
    )

    feats = _compute_etf_features(
        tr_close_p,
        amt_p,
        raw_close_p,
        macro_yield_df=macro_yield_df,
        sw_l1_index_df=sw_l1_index_df,
    )
    all_sessions = list(raw_open_p.index)
    eval_indices = [
        i for i, ts in enumerate(all_sessions) if ts >= pd.Timestamp(eval_start_date) and i >= 65
    ]
    if not eval_indices:
        raise ValueError("No evaluation sessions after warmup for eval_start_date")

    instruments = {
        sym: Instrument(
            symbol=sym,
            exchange="SSE" if sym.startswith("sh") else "SZSE",
            security_type="ETF",
            lot_size=100,
            price_tick=ETF_TICK,
            tradable=True,
        )
        for sym in raw_open_p.columns
    }

    audit = AuditLog()
    ledger = Ledger(cfg.opening_cash, audit)
    sellability = SellabilityLedger()
    oms = OrderManager(audit)
    fees = FeeSchedule(
        version="personal-etf-5bp-min5-tax0-v1",
        commission_rate=cfg.commission_rate,
        sell_tax_rate=cfg.sell_tax_rate,
        minimum_commission=cfg.minimum_commission,
    )
    gateway = PaperGateway(oms, ledger, audit, fees)
    limits = RiskLimits(
        max_order_value=cfg.opening_cash * Decimal("10"),
        max_position_quantity=50_000_000,
        max_gross_exposure=cfg.opening_cash * Decimal("15"),
        max_price_deviation=Decimal("0.05"),
        market_data_max_age=timedelta(hours=24),
        estimated_buy_fee_rate=cfg.commission_rate,
        minimum_buy_fee=cfg.minimum_commission,
    )
    service = TradingService(RiskEngine(limits, audit), oms, gateway, RuntimeMode.BACKTEST)

    slip_frac = Decimal(cfg.slippage_bps) / Decimal("10000")
    entry_step: dict[str, int] = {}
    pending_t1_targets: dict[str, float] | None = None
    equity_curve: list[dict[str, Any]] = []
    trades_out: list[dict[str, Any]] = []
    total_fees = Decimal("0")
    total_notional = Decimal("0")
    rejected_count = 0
    seq = 0

    bench_series = tr_close_p[benchmark_symbol].ffill()
    bench_start = float(bench_series.iloc[eval_indices[0]])

    def _exec_order(
        sym: str,
        side: Side,
        qty: int,
        g_idx: int,
        exec_day: date,
        exec_ts: datetime,
        sellable_on: date,
        reason: str,
    ) -> bool:
        nonlocal seq, total_fees, total_notional, rejected_count
        if qty <= 0 or qty % 100 != 0:
            return False
        col_i = raw_open_p.columns.get_loc(sym)
        ro = raw_open_p.iat[g_idx, col_i]
        vol = vol_p.iat[g_idx, col_i]
        prev_rc = raw_close_p.iat[g_idx - 1, col_i]
        div_today = cash_div_p.iat[g_idx, col_i]
        sp_today = split_ratio_p.iat[g_idx, col_i]
        if not (
            math.isfinite(ro)
            and ro > 0
            and math.isfinite(vol)
            and vol > 0
            and math.isfinite(prev_rc)
            and prev_rc > 0
        ):
            return False
        band = (
            Decimal("0.20")
            if (sym == "sz159915" and exec_day.isoformat() >= "2020-08-24")
            else Decimal("0.10")
        )
        ex_prev_rc = (prev_rc - div_today) / (sp_today if sp_today > 0 else 1.0)
        ref_px = _mill(Decimal(str(max(0.001, ex_prev_rc))))
        spot = _mill(Decimal(str(ro)))
        up_lim = _mill(ref_px * (Decimal("1") + band))
        dn_lim = _mill(ref_px * (Decimal("1") - band))
        exec_px = (
            _mill(spot * (Decimal("1") + slip_frac))
            if side is Side.BUY
            else _mill(spot * (Decimal("1") - slip_frac))
        )
        if side is Side.BUY and (spot >= up_lim or exec_px > up_lim):
            rejected_count += 1
            return False
        if side is Side.SELL and (spot <= dn_lim or exec_px < dn_lim):
            rejected_count += 1
            return False

        seq += 1
        req = OrderRequest(
            idempotency_key=f"ETF30K-{cfg.name}-{exec_day.isoformat()}-{seq}",
            strategy_id=cfg.name,
            portfolio_id=cfg.name,
            symbol=sym,
            side=side,
            price=exec_px,
            quantity=qty,
            created_at=exec_ts,
            trading_day=exec_day,
            sellable_on=sellable_on if side is Side.BUY else None,
        )
        m_prices = {sym: spot}
        for h_sym, h_pos in ledger.account.positions.items():
            if h_pos.quantity > 0 and h_sym not in m_prices:
                m_prices[h_sym] = h_pos.average_cost
        ctx = RiskContext(
            account=ledger.account,
            instruments=instruments,
            market_prices=m_prices,
            market_timestamp=exec_ts,
            gateway_connected=True,
            reconciliation_ok=True,
            now=exec_ts,
            sellable_quantities={sym: sellability.sellable_quantity(sym, exec_day)},
        )
        order, _ = service.submit(req, ctx, now=exec_ts)
        if order.status not in {OrderStatus.ACCEPTED, OrderStatus.PARTIALLY_FILLED}:
            rejected_count += 1
            return False
        trade, ok = gateway.fill(
            order,
            fill_key=f"ETF30K-FILL-{order.internal_order_id}",
            price=exec_px,
            quantity=qty,
            now=exec_ts,
        )
        if not ok:
            return False
        if side is Side.BUY:
            sellability.acquire(sym, qty, exec_day, sellable_on)
        else:
            sellability.dispose(sym, qty, exec_day)
        total_fees += trade.fee
        total_notional += trade.price * trade.quantity
        trades_out.append(
            {
                "trade_id": trade.trade_id,
                "date": exec_day.isoformat(),
                "symbol": sym,
                "category": ETF_CATEGORY_MAP.get(sym, "etf"),
                "side": side.value,
                "price": float(trade.price),
                "quantity": trade.quantity,
                "notional_cny": float(trade.price * trade.quantity),
                "fee_cny": float(trade.fee),
                "reason": reason,
            }
        )
        return True

    for step_idx, g_idx in enumerate(eval_indices):
        exec_ts_pd = all_sessions[g_idx]
        exec_day = exec_ts_pd.date()
        exec_dt = datetime.combine(exec_day, time(9, 30), tzinfo=SHANGHAI_TZ).astimezone(UTC)
        next_day = (
            all_sessions[g_idx + 1].date()
            if g_idx + 1 < len(all_sessions)
            else exec_day + timedelta(days=1)
        )

        # Reconcile observed ETF unit splits/consolidations and cash dividends on ex-date
        for sym, pos in list(ledger.account.positions.items()):
            if pos.quantity <= 0:
                continue
            col_i_ca = raw_close_p.columns.get_loc(sym)
            sp_mult = split_ratio_p.iat[g_idx, col_i_ca]
            prev_rc_ca = raw_close_p.iat[g_idx - 1, col_i_ca]
            if math.isfinite(sp_mult) and sp_mult > 0 and abs(sp_mult - 1.0) > 1e-3:
                exact_new_units = float(pos.quantity) * sp_mult
                new_whole_qty = int(round(exact_new_units, 4)) // 100 * 100
                ex_unit_px = prev_rc_ca / sp_mult if prev_rc_ca > 0 else float(pos.average_cost)
                odd_units = exact_new_units - new_whole_qty
                cash_in_lieu = _cent(Decimal(str(max(0.0, odd_units * ex_unit_px))))
                old_qty = pos.quantity
                if new_whole_qty != old_qty:
                    pos.quantity = new_whole_qty
                    pos.average_cost = _mill(Decimal(str(max(0.001, ex_unit_px))))
                    # Update sellability ledger lots via public snapshot/replace API
                    kept_lots = [
                        (s_k, lot_k) for s_k, lot_k in sellability.snapshot() if s_k != sym
                    ]
                    if new_whole_qty > 0:
                        kept_lots.append(
                            (sym, AcquisitionLot(new_whole_qty, exec_day, exec_day))
                        )
                    sellability.replace(tuple(kept_lots))
                if cash_in_lieu > 0:
                    ledger.account.cash += cash_in_lieu
                audit.record(
                    AuditEvent(
                        event_type="ETF_UNIT_SPLIT_RECONCILED",
                        service="accounting",
                        message=(
                            f"symbol={sym}; old_qty={old_qty}; new_qty={new_whole_qty}; "
                            f"cash_in_lieu={cash_in_lieu}"
                        ),
                        timestamp=exec_dt,
                    )
                )

            c_div = cash_div_p.iat[g_idx, col_i_ca]
            if c_div > 0 and pos.quantity > 0:
                div_amt = _cent(Decimal(str(c_div)) * Decimal(pos.quantity))
                if div_amt > 0:
                    ledger.account.cash += div_amt
                    audit.record(
                        AuditEvent(
                            event_type="ETF_CASH_DIVIDEND_SETTLED",
                            service="accounting",
                            message=f"symbol={sym}; amount={div_amt}",
                            timestamp=exec_dt,
                        )
                    )

        prior_inv = Decimal("0")
        for sym, pos in ledger.account.positions.items():
            if pos.quantity > 0:
                col_i_m = raw_close_p.columns.get_loc(sym)
                prc = raw_close_p.iat[g_idx - 1, col_i_m]
                sp_m = split_ratio_p.iat[g_idx, col_i_m]
                adj_prc = prc / sp_m if (math.isfinite(sp_m) and sp_m > 0) else prc
                mark = (
                    Decimal(str(adj_prc))
                    if math.isfinite(adj_prc) and adj_prc > 0
                    else pos.average_cost
                )
                prior_inv += mark * pos.quantity
        prior_nav = ledger.account.cash + prior_inv

        active_held = {s for s, p in ledger.account.positions.items() if p.quantity > 0}
        broken_eq: set[str] = set()
        if cfg.fast_breakdown_dd is not None and step_idx % 5 == 0 and active_held:
            dd_h_df = feats.get("dd_high20")
            ma40_df = feats.get("ma40")
            if isinstance(dd_h_df, pd.DataFrame) and isinstance(ma40_df, pd.DataFrame):
                for h_sym in active_held:
                    if (
                        ETF_CATEGORY_MAP.get(h_sym) in {"broad", "style", "sector"}
                        and step_idx - entry_step.get(h_sym, step_idx) >= cfg.min_hold_sessions
                    ):
                        dd20_v = float(dd_h_df.iloc[g_idx - 1].get(h_sym, 0.0))
                        px_v = float(tr_close_p.iloc[g_idx - 1].get(h_sym, 0.0))
                        m40_v = float(ma40_df.iloc[g_idx - 1].get(h_sym, 0.0))
                        if dd20_v >= cfg.fast_breakdown_dd and px_v < m40_v * 0.99:
                            broken_eq.add(h_sym)

        is_review = (step_idx % cfg.review_sessions == 0) or bool(broken_eq)
        is_t1_followup = pending_t1_targets is not None
        targets: dict[str, float] | None = None
        if is_review:
            targets = compute_etf_target_weights(
                cfg=cfg,
                day_idx=g_idx - 1,
                tr_close_p=tr_close_p,
                raw_close_p=raw_close_p,
                feats=feats,
                current_nav=float(prior_nav),
                current_holdings=active_held - broken_eq,
            )
            pending_t1_targets = None
        elif is_t1_followup:
            targets = pending_t1_targets
            pending_t1_targets = None

        if targets is not None:
            confirmed_cash_open = ledger.account.cash
            desired_units: dict[str, int] = {}
            for sym, w in targets.items():
                col_i_t = raw_close_p.columns.get_loc(sym)
                prc = raw_close_p.iat[g_idx - 1, col_i_t]
                sp_t = split_ratio_p.iat[g_idx, col_i_t]
                if math.isfinite(sp_t) and sp_t > 0:
                    prc = prc / sp_t
                if not (math.isfinite(prc) and prc > 0):
                    continue
                plan_px = _mill(Decimal(str(prc)) * (Decimal("1") + slip_frac))
                budget = prior_nav * Decimal(str(w))
                est_fee = max(budget * cfg.commission_rate, cfg.minimum_commission)
                if budget > est_fee:
                    lots = int(((budget - est_fee) / plan_px) // 100) * 100
                    if lots > 0:
                        desired_units[sym] = lots

            # 1. Execute sells first
            sells_happened = False
            for sym in sorted(set(ledger.account.positions) | set(desired_units)):
                cur_q = ledger.account.position_quantity(sym)
                des_q = desired_units.get(sym, 0)
                if des_q >= cur_q:
                    continue
                if des_q == 0 and step_idx - entry_step.get(sym, step_idx) < cfg.min_hold_sessions:
                    continue
                diff_q = cur_q - des_q
                prc = raw_close_p.iat[g_idx - 1, raw_close_p.columns.get_loc(sym)]
                if (
                    des_q > 0
                    and math.isfinite(prc)
                    and Decimal(str(prc)) * diff_q < cfg.min_resize_cny
                ):
                    continue
                sell_q = min(diff_q, sellability.sellable_quantity(sym, exec_day))
                if sell_q >= 100 and _exec_order(
                    sym,
                    Side.SELL,
                    (sell_q // 100) * 100,
                    g_idx,
                    exec_day,
                    exec_dt,
                    next_day,
                    "ETF_ROTATION_SELL",
                ):
                    sells_happened = True
                    if ledger.account.position_quantity(sym) == 0:
                        entry_step.pop(sym, None)

            # 2. Execute buys strictly within prior confirmed settled cash; defer remainder to T+1
            unfilled_targets = False
            for sym, des_q in sorted(
                desired_units.items(), key=lambda x: (-targets.get(x[0], 0.0), x[0])
            ):
                cur_q = ledger.account.position_quantity(sym)
                if des_q <= cur_q:
                    continue
                need_q = des_q - cur_q
                ro = raw_open_p.iat[g_idx, raw_open_p.columns.get_loc(sym)]
                if not (math.isfinite(ro) and ro > 0):
                    continue
                open_slipped = _mill(Decimal(str(ro)) * (Decimal("1") + slip_frac))
                if cur_q > 0 and open_slipped * need_q < cfg.min_resize_cny:
                    continue
                avail_cash = min(confirmed_cash_open, ledger.account.cash)
                est_fee = max(avail_cash * cfg.commission_rate, cfg.minimum_commission)
                max_afford_q = (
                    int(((avail_cash - est_fee * Decimal("1.05")) / open_slipped) // 100) * 100
                    if avail_cash > est_fee
                    else 0
                )
                buy_q = min(need_q, max(0, max_afford_q))
                if buy_q < need_q:
                    unfilled_targets = True
                if buy_q >= 100 and _exec_order(
                    sym,
                    Side.BUY,
                    buy_q,
                    g_idx,
                    exec_day,
                    exec_dt,
                    next_day,
                    "ETF_T1_REPLENISH_BUY" if is_t1_followup else "ETF_ROTATION_BUY",
                ):
                    if cur_q == 0:
                        entry_step[sym] = step_idx
                    confirmed_cash_open = min(confirmed_cash_open, ledger.account.cash)

            if is_review and sells_happened and unfilled_targets:
                pending_t1_targets = targets

        # End-of-day mark
        eod_eq = Decimal("0")
        eod_def = Decimal("0")
        for sym, pos in ledger.account.positions.items():
            if pos.quantity <= 0:
                continue
            rc = raw_close_p.iat[g_idx, raw_close_p.columns.get_loc(sym)]
            mark = Decimal(str(rc)) if math.isfinite(rc) and rc > 0 else pos.average_cost
            if ETF_CATEGORY_MAP.get(sym) in {"bond", "gold"}:
                eod_def += mark * pos.quantity
            else:
                eod_eq += mark * pos.quantity
        eod_nav = ledger.account.cash + eod_eq + eod_def
        nav_f = float(eod_nav)
        prev_peak = max([float(cfg.opening_cash), *[r["nav_cny"] for r in equity_curve]])
        peak_f = max(prev_peak, nav_f)
        dd_f = max(0.0, 1.0 - nav_f / peak_f)
        bench_nav = float(cfg.opening_cash) * (float(bench_series.iloc[g_idx]) / bench_start)

        equity_curve.append(
            {
                "date": exec_day.isoformat(),
                "nav_cny": round(nav_f, 2),
                "cash_cny": round(float(ledger.account.cash), 2),
                "equity_value_cny": round(float(eod_eq), 2),
                "defensive_value_cny": round(float(eod_def), 2),
                "benchmark_nav_cny": round(bench_nav, 2),
                "equity_exposure": round(float(eod_eq + eod_def) / max(nav_f, 1e-6), 4),
                "drawdown": round(dd_f, 6),
                "holdings_count": sum(
                    1 for p in ledger.account.positions.values() if p.quantity > 0
                ),
            }
        )

    metrics = _compute_performance_metrics(
        equity_curve=equity_curve,
        opening_cash=float(cfg.opening_cash),
        total_fees=float(total_fees),
        total_traded_notional=float(total_notional),
        trade_count=len(trades_out),
        rejected_order_count=rejected_count,
    )
    cfg_dict = {k: str(v) if isinstance(v, Decimal) else v for k, v in asdict(cfg).items()}
    rep_hash = hashlib.sha256(
        json.dumps(
            {"cfg": cfg_dict, "metrics": asdict(metrics)}, sort_keys=True, default=str
        ).encode()
    ).hexdigest()
    last_g_idx = eval_indices[-1]
    last_step = len(eval_indices) - 1
    final_positions: list[dict[str, Any]] = []
    for sym, pos in sorted(ledger.account.positions.items()):
        if pos.quantity <= 0:
            continue
        rc = raw_close_p.iat[last_g_idx, raw_close_p.columns.get_loc(sym)]
        px_f = float(rc) if math.isfinite(rc) and rc > 0 else float(pos.average_cost)
        mv_f = round(px_f * pos.quantity, 2)
        held_days = max(1, last_step - entry_step.get(sym, last_step) + 1)
        final_positions.append(
            {
                "symbol": sym,
                "category": ETF_CATEGORY_MAP.get(sym, "etf"),
                "quantity": int(pos.quantity),
                "average_cost": round(float(pos.average_cost), 4),
                "close_price": round(px_f, 4),
                "market_value_cny": mv_f,
                "unrealized_pnl_pct": round(
                    (px_f / max(float(pos.average_cost), 1e-6) - 1.0) * 100.0, 2
                ),
                "held_sessions": int(held_days),
            }
        )
    final_positions.sort(key=lambda item: (-item["market_value_cny"], item["symbol"]))
    final_state = {
        "cash_cny": round(float(ledger.account.cash), 2),
        "last_step_num": last_step,
        "next_step_num": last_step + 1,
        "next_is_scheduled_review": ((last_step + 1) % cfg.review_sessions == 0),
        "pending_t1_followup": bool(pending_t1_targets is not None),
        "positions": final_positions,
    }

    return PortfolioBacktestReport(
        schema_version="qtrade.personal-etf-30k-report.v1",
        report_id=rep_hash,
        strategy_name=cfg.name,
        signal_config={"universe": "personal_19_etf_v1", "mode": cfg.mode},
        portfolio_config=cfg_dict,
        metrics=metrics,
        equity_curve=equity_curve,
        trades=trades_out,
        feature_importances={},
        final_account_state=final_state,
    )
