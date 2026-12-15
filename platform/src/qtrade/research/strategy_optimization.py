"""Safety-compliant multi-factor & portfolio optimization engine for QTrade.

All simulated orders traverse the mandatory pipeline:
portfolio -> RiskEngine -> OrderManager -> ReservationBook -> PaperGateway,
with lot-level T+1 sellability tracked by SellabilityLedger and fail-closed
LIVE_TRADING_ENABLED=false enforcement.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from qtrade.accounting import Ledger, SellabilityLedger
from qtrade.audit import AuditEvent, AuditLog
from qtrade.config import SafetyConfig
from qtrade.domain import Instrument, OrderRequest, OrderStatus, RuntimeMode, Side
from qtrade.execution import FeeSchedule, PaperGateway
from qtrade.oms import OrderManager
from qtrade.research.walk_forward import WalkForwardConfig, build_walk_forward_splits
from qtrade.risk import RiskContext, RiskEngine, RiskLimits
from qtrade.service import TradingService

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
SCHEMA_VERSION = "qtrade.strategy-optimization-report.v1"

NATIVE9_FACTORS: tuple[str, ...] = (
    "momentum20",
    "reversal5",
    "lowvol20",
    "momentum60",
    "reversal1",
    "lowvol10",
    "price_volume_corr20",
    "liquidity_amount20",
    "rsv20",
)

ALPHA24_FACTORS: tuple[str, ...] = (
    *NATIVE9_FACTORS,
    "reversal3",
    "sharpe_mom10",
    "sharpe_mom20",
    "sharpe_mom60",
    "trend_r2_20",
    "ma_align_10_20_60",
    "overnight_rev5",
    "intraday_drift10",
    "amihud_illiq20",
    "turnover_accel_5_20",
    "upper_shadow10",
    "clv10",
    "downside_vol20",
    "neg_max_ret10",
    "beta60",
)

ALPHA36_FACTORS: tuple[str, ...] = (
    *ALPHA24_FACTORS,
    "high60_proximity",
    "ind_mom5",
    "ind_mom20",
    "rel_ind_rev5",
    "rel_ind_mom20",
    "ind_breadth20",
    "ind_amt_accel",
    "size_x_small_spread",
    "lowvol_x_div_spread",
    "lowvol_x_rate_drop",
    "beta_x_mkt_breadth",
    "mom_x_rate_spread",
)

ALPHA48_FACTORS: tuple[str, ...] = (
    *ALPHA36_FACTORS,
    "vwap_close_drift10",
    "amt_stability20",
    "idio_vol20",
    "resid_mom20",
    "info_discrete20",
    "up_down_vol_asym20",
    "amp_compress_5_20",
    "overnight_rev20",
    "intraday_sharpe20",
    "high120_proximity",
    "mom_60_20",
    "ind_mom60",
)

HF16_FACTOR_NAMES: tuple[str, ...] = (
    "hf_rv",
    "hf_downside_rv_ratio",
    "hf_upside_rv_ratio",
    "hf_return_skew",
    "hf_return_kurt",
    "hf_close_vs_vwap",
    "hf_open30m_ret",
    "hf_midday_ret",
    "hf_last30m_ret",
    "hf_smart_money_spread",
    "hf_vol_price_corr",
    "hf_up_vol_share",
    "hf_vol_conc_top10pct",
    "hf_amihud_1m",
    "hf_intraday_max_dd",
    "hf_bar_efficiency",
)

ALPHA64_HF_FACTORS: tuple[str, ...] = (
    *ALPHA48_FACTORS,
    *HF16_FACTOR_NAMES,
)

HF8_ELITE_NAMES: tuple[str, ...] = (
    "hf_amihud_1m",
    "hf_return_kurt",
    "hf_rv",
    "hf_intraday_max_dd",
    "hf_up_vol_share",
    "hf_return_skew",
    "hf_downside_rv_ratio",
    "hf_last30m_ret",
)

FUND8_INDICATOR_NAMES: tuple[str, ...] = (
    "fund_ep_ttm",
    "fund_bp",
    "fund_sp_ttm",
    "fund_dv_ttm",
    "fund_neg_turnover_f20",
    "fund_turnover_f_shock",
    "fund_neg_vol_ratio5",
    "fund_neg_log_cmv",
)

ALPHA64_V5_HF_FUND_FACTORS: tuple[str, ...] = (
    *ALPHA48_FACTORS,
    *HF8_ELITE_NAMES,
    *FUND8_INDICATOR_NAMES,
)

HF2_SMART_NAMES: tuple[str, ...] = (
    "hf2_bipower_jump",
    "hf2_realized_bipower_vol",
    "hf2_pm_minus_am_ret",
    "hf2_open_to_vwap",
    "hf2_am60_vol_share",
    "hf2_last30_vol_share",
    "hf2_vwap_slope_am_pm",
    "hf2_signed_vol_imb",
)

ALPHA48_V6_COMPACT_SMART_FACTORS: tuple[str, ...] = (
    *ALPHA36_FACTORS,
    "idio_vol20",
    "ind_mom60",
    "hf_amihud_1m",
    "hf_return_kurt",
    "hf_return_skew",
    "hf_downside_rv_ratio",
    "fund_turnover_f_shock",
    "fund_neg_vol_ratio5",
    "hf2_bipower_jump",
    "hf2_pm_minus_am_ret",
    "hf2_am60_vol_share",
    "hf2_signed_vol_imb",
)

ALPHA51_V8_DEEP_ELITE_FACTORS: tuple[str, ...] = (
    *ALPHA36_FACTORS,
    "idio_vol20",
    "ind_mom60",
    "hf_amihud_1m",
    "hf_return_kurt",
    "hf_return_skew",
    "hf_downside_rv_ratio",
    "fund_turnover_f_shock",
    "fund_neg_vol_ratio5",
    "hf2_open_to_vwap",
    "hf2_am60_vol_share",
    "hf2_realized_bipower_vol",
    "hf2_bipower_jump",
    "hf2_last30_vol_share",
    "hf2_vwap_slope_am_pm",
    "hf2_pm_minus_am_ret",
)

DEFAULT_LIMITATIONS: tuple[str, ...] = (
    "SIMULATION_ONLY_LIVE_TRADING_DISABLED_BY_BUILD",
    "DAILY_OPEN_EXECUTION_APPROXIMATION_NO_INTRADAY_AUCTION_QUEUE_REPLAY",
    "CURRENT_CANDIDATE_UNIVERSE_RETAINS_SURVIVORSHIP_AND_SELECTION_LIMITATIONS",
    "CORPORATE_ACTIONS_RECONCILED_FROM_OBSERVED_HFQ_FACTOR_RATIOS_NOT_EXCHANGE_LEDGER",
)


def _canonical_digest(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _quantize_cent(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _quantize_mill(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)


def assert_simulation_safety() -> SafetyConfig:
    """Fail closed if live trading is enabled or runtime mode is invalid."""
    cfg = SafetyConfig.from_environment()
    if cfg.live_trading_enabled:
        raise ValueError("LIVE_TRADING_MUST_REMAIN_FALSE")
    return cfg


@dataclass(frozen=True, slots=True)
class SignalEngineConfig:
    feature_set: Literal[
        "native9",
        "alpha24_micro",
        "alpha36_enriched",
        "alpha48_nextgen",
        "alpha64_hf_microstructure",
        "alpha_v5_hf_fund",
        "alpha_v6_compact_smart",
        "alpha_v8_deep_elite",
    ] = "alpha24_micro"
    cross_sectional_neutralize: bool = True
    industry_neutralize: bool = False
    winsorize_mad: float = 3.0
    label_horizon_sessions: int = 5
    secondary_horizon_sessions: int | None = None
    secondary_horizon_weight: float = 0.35
    label_mode: Literal[
        "close_to_close_1d", "open_to_open_horizon", "open_to_open_vol_adjusted"
    ] = "open_to_open_vol_adjusted"
    model_family: Literal[
        "lgbm",
        "ridge",
        "lgbm_ridge_ensemble",
        "xgb_ridge_ensemble",
        "catboost_ridge_ensemble",
        "lgbm_xgb_cat_ridge",
    ] = "lgbm_ridge_ensemble"
    lgbm_loss: Literal["regression", "huber"] = "regression"
    refit_mode: Literal["static_initial", "expanding_walk_forward", "rolling_walk_forward"] = (
        "expanding_walk_forward"
    )
    train_sessions: int = 240
    validation_sessions: int = 60
    step_sessions: int = 60
    recency_halflife_sessions: float | None = None
    multi_memory_blend_weight: float = 0.0
    score_ema_span: int = 1
    seed: int = 20261025

    def __post_init__(self) -> None:
        if self.label_horizon_sessions < 1 or self.label_horizon_sessions > 30:
            raise ValueError("label_horizon_sessions must be in [1, 30]")
        if self.secondary_horizon_sessions is not None and (
            self.secondary_horizon_sessions < 2 or self.secondary_horizon_sessions > 40
        ):
            raise ValueError("secondary_horizon_sessions must be in [2, 40]")
        if not (0.0 <= self.secondary_horizon_weight <= 0.8):
            raise ValueError("secondary_horizon_weight must be in [0.0, 0.8]")
        if self.recency_halflife_sessions is not None and self.recency_halflife_sessions < 30.0:
            raise ValueError("recency_halflife_sessions must be >= 30 sessions when set")
        if not (0.0 <= self.multi_memory_blend_weight <= 0.8):
            raise ValueError("multi_memory_blend_weight must be in [0.0, 0.8]")
        if self.score_ema_span < 1 or self.score_ema_span > 20:
            raise ValueError("score_ema_span must be in [1, 20]")
        if self.winsorize_mad <= 0:
            raise ValueError("winsorize_mad must be positive")
        if min(self.train_sessions, self.validation_sessions, self.step_sessions) < 20:
            raise ValueError("walk-forward windows must be at least 20 sessions")


@dataclass(frozen=True, slots=True)
class PortfolioOptimizationConfig:
    name: str
    opening_cash: Decimal = Decimal("1000000")
    security_type: Literal["STOCK", "ETF"] = "STOCK"
    sellability_lag_days: int = 1
    lot_size: int = 100
    price_tick: Decimal = Decimal("0.01")
    price_limit_fraction: Decimal | None = Decimal("0.10")
    topk: int = 20
    retain_topk: int = 20
    max_drops_per_rebalance: int | None = None
    rebalance_sessions: int = 5
    min_hold_sessions: int = 5
    max_hold_sessions: int = 20
    base_target_exposure: Decimal = Decimal("0.80")
    max_single_weight: Decimal = Decimal("0.15")
    commission_rate: Decimal = Decimal("0.00025")
    sell_tax_rate: Decimal = Decimal("0.0005")
    transfer_rate: Decimal = Decimal("0.00001")
    minimum_commission: Decimal = Decimal("5.00")
    slippage_bps_per_side: Decimal = Decimal("5")
    min_order_notional: Decimal = Decimal("2000")
    cost_gate_score_z: float = 0.0
    cost_gate_roundtrip_Cap: Decimal = Decimal("0.010")
    anti_chase_daily_return: float | None = None
    t1_cash_replenishment: bool = False
    prior_confirmed_cash_only: bool = True
    regime_mode: Literal[
        "none", "binary_ma60_p3", "vol_targeted_trend", "breadth_crash_guard"
    ] = "none"
    target_annual_vol: float = 0.18
    drawdown_derisk_start: float | None = None
    drawdown_halt_limit: float | None = None
    position_sizing: Literal["equal", "inv_vol_conviction"] = "equal"
    defensive_etf_symbol: str | None = None
    max_per_industry: int | None = None
    waterfall_breadth_threshold: float | None = None
    waterfall_ret5_threshold: float = -0.045
    waterfall_target_exposure: Decimal = Decimal("0.00")

    def __post_init__(self) -> None:
        if self.opening_cash <= 0:
            raise ValueError("opening_cash must be positive")
        if self.topk < 1 or self.retain_topk < self.topk:
            raise ValueError("retain_topk must be >= topk >= 1")
        if self.max_drops_per_rebalance is not None and self.max_drops_per_rebalance < 1:
            raise ValueError("max_drops_per_rebalance must be >= 1 when set")
        if self.max_per_industry is not None and self.max_per_industry < 1:
            raise ValueError("max_per_industry must be >= 1 when set")
        if self.rebalance_sessions < 1:
            raise ValueError("rebalance_sessions must be >= 1")
        if self.sellability_lag_days < 0:
            raise ValueError("sellability_lag_days cannot be negative")
        if not (Decimal("0") < self.base_target_exposure <= Decimal("0.96")):
            raise ValueError("base_target_exposure must be in (0, 0.96]")


@dataclass(frozen=True, slots=True)
class PortfolioBacktestMetrics:
    total_return_net: float
    cagr_net: float
    benchmark_return: float
    excess_return_net: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    win_rate_daily: float
    turnover_annualized: float
    total_fees_cny: float
    fee_drag_pct_of_initial: float
    avg_equity_exposure: float
    trade_count: int
    rejected_order_count: int
    sessions_evaluated: int


@dataclass(frozen=True, slots=True)
class PortfolioBacktestReport:
    schema_version: str
    report_id: str
    strategy_name: str
    signal_config: dict[str, Any]
    portfolio_config: dict[str, Any]
    metrics: PortfolioBacktestMetrics
    equity_curve: list[dict[str, Any]]
    trades: list[dict[str, Any]]
    feature_importances: dict[str, float]
    limitations: tuple[str, ...] = DEFAULT_LIMITATIONS
    final_account_state: dict[str, Any] | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "report_id": self.report_id,
            "strategy_name": self.strategy_name,
            "signal_config": self.signal_config,
            "portfolio_config": self.portfolio_config,
            "metrics": asdict(self.metrics),
            "feature_importances": self.feature_importances,
            "trade_count": len(self.trades),
            "sessions": len(self.equity_curve),
            "limitations": list(self.limitations),
            "live_trading_enabled": False,
            "external_order_transmission": False,
        }


def _rolling_r2(log_prices: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Compute causal rolling R^2 of log-price against linear time index."""
    t = np.arange(window, dtype=float)
    t_centered = t - t.mean()
    denom_t = float(np.sum(t_centered**2))
    values = log_prices.to_numpy(dtype=float)
    out = np.full_like(values, np.nan)
    for idx in range(window - 1, values.shape[0]):
        chunk = values[idx - window + 1 : idx + 1, :]
        mean_y = np.mean(chunk, axis=0, keepdims=True)
        centered_y = chunk - mean_y
        cov = np.sum(centered_y * t_centered[:, None], axis=0)
        ss_y = np.sum(centered_y**2, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = np.where(ss_y > 1e-12, (cov**2) / (denom_t * ss_y), 0.0)
            signed_r2 = np.sign(cov) * np.clip(r2, 0.0, 1.0)
        out[idx, :] = signed_r2
    return pd.DataFrame(out, index=log_prices.index, columns=log_prices.columns)


def compute_factor_panel(
    market_df: pd.DataFrame,
    *,
    benchmark_symbol: str,
    feature_set: Literal[
        "native9",
        "alpha24_micro",
        "alpha36_enriched",
        "alpha48_nextgen",
        "alpha64_hf_microstructure",
        "alpha_v5_hf_fund",
        "alpha_v6_compact_smart",
        "alpha_v8_deep_elite",
    ] = "alpha24_micro",
    external_context: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute strictly causal daily factors on HFQ price/volume panel.

    Required columns in ``market_df``:
    ``date``, ``symbol``, ``hfq_open``, ``hfq_high``, ``hfq_low``, ``hfq_close``,
    ``volume``, ``amount``.
    """
    required = {
        "date",
        "symbol",
        "hfq_open",
        "hfq_high",
        "hfq_low",
        "hfq_close",
        "volume",
        "amount",
    }
    missing = required - set(market_df.columns)
    if missing:
        raise ValueError(f"market_df missing required columns: {sorted(missing)}")

    df = market_df.copy()
    df["datetime"] = pd.to_datetime(df["date"])
    df = df.sort_values(["datetime", "symbol"]).drop_duplicates(["datetime", "symbol"])

    open_p = df.pivot(index="datetime", columns="symbol", values="hfq_open").astype(float)
    high_p = df.pivot(index="datetime", columns="symbol", values="hfq_high").astype(float)
    low_p = df.pivot(index="datetime", columns="symbol", values="hfq_low").astype(float)
    close_p = df.pivot(index="datetime", columns="symbol", values="hfq_close").astype(float)
    vol_p = df.pivot(index="datetime", columns="symbol", values="volume").astype(float)
    amt_p = df.pivot(index="datetime", columns="symbol", values="amount").astype(float)

    ret1 = close_p / close_p.shift(1) - 1.0
    log_close = np.log(close_p.where(close_p > 0))
    log_vol = np.log(vol_p.clip(lower=0.0) + 1.0)

    factors: dict[str, pd.DataFrame] = {}
    # QTrade native9 exact semantic equivalents
    factors["momentum20"] = close_p / close_p.shift(20) - 1.0
    factors["reversal5"] = 1.0 - close_p / close_p.shift(5)
    factors["lowvol20"] = -ret1.rolling(20, min_periods=20).std(ddof=1)
    factors["momentum60"] = close_p / close_p.shift(60) - 1.0
    factors["reversal1"] = 1.0 - close_p / close_p.shift(1)
    factors["lowvol10"] = -ret1.rolling(10, min_periods=10).std(ddof=1)
    # Vectorized 20-day rolling Pearson correlation (exact & 15x faster on 2,759+ stocks)
    both_cv = close_p.notna() & log_vol.notna()
    cp_m = close_p.where(both_cv)
    lv_m = log_vol.where(both_cv)
    ex_c = cp_m.rolling(20, min_periods=20).mean()
    ey_v = lv_m.rolling(20, min_periods=20).mean()
    exy_cv = (cp_m * lv_m).rolling(20, min_periods=20).mean()
    vx_c = ((cp_m * cp_m).rolling(20, min_periods=20).mean() - ex_c * ex_c).clip(lower=0.0)
    vy_v = ((lv_m * lv_m).rolling(20, min_periods=20).mean() - ey_v * ey_v).clip(lower=0.0)
    denom_cv = np.sqrt(vx_c * vy_v)
    valid_denom = denom_cv.where(denom_cv > 1e-12)
    factors["price_volume_corr20"] = -(exy_cv - ex_c * ey_v).where(denom_cv > 1e-12) / valid_denom
    factors["liquidity_amount20"] = np.log(
        amt_p.rolling(20, min_periods=20).mean().clip(lower=0.0) + 1.0
    )
    low_min20 = low_p.rolling(20, min_periods=20).min()
    high_max20 = high_p.rolling(20, min_periods=20).max()
    factors["rsv20"] = (close_p - low_min20) / (high_max20 - low_min20 + 1e-12)

    if feature_set in {
        "alpha24_micro",
        "alpha36_enriched",
        "alpha48_nextgen",
        "alpha64_hf_microstructure",
        "alpha_v5_hf_fund",
        "alpha_v6_compact_smart",
        "alpha_v8_deep_elite",
    }:
        vol10 = ret1.rolling(10, min_periods=10).std(ddof=1) + 1e-8
        vol20 = ret1.rolling(20, min_periods=20).std(ddof=1) + 1e-8
        vol60 = ret1.rolling(60, min_periods=60).std(ddof=1) + 1e-8
        factors["reversal3"] = 1.0 - close_p / close_p.shift(3)
        factors["sharpe_mom10"] = (close_p / close_p.shift(10) - 1.0) / (vol10 * math.sqrt(10.0))
        factors["sharpe_mom20"] = factors["momentum20"] / (vol20 * math.sqrt(20.0))
        factors["sharpe_mom60"] = factors["momentum60"] / (vol60 * math.sqrt(60.0))
        factors["trend_r2_20"] = _rolling_r2(log_close, window=20)

        ma10 = close_p.rolling(10, min_periods=10).mean()
        ma20 = close_p.rolling(20, min_periods=20).mean()
        ma60 = close_p.rolling(60, min_periods=60).mean()
        factors["ma_align_10_20_60"] = (ma10 / (ma20 + 1e-12) - 1.0) + (ma20 / (ma60 + 1e-12) - 1.0)

        # A-share T+1 overnight gap mean-reversion vs intraday accumulation drift
        overnight_ret = np.log(
            (open_p / close_p.shift(1)).where((open_p > 0) & (close_p.shift(1) > 0))
        )
        intraday_ret = np.log((close_p / open_p).where((close_p > 0) & (open_p > 0)))
        factors["overnight_rev5"] = -overnight_ret.rolling(5, min_periods=5).sum()
        factors["intraday_drift10"] = intraday_ret.rolling(10, min_periods=10).sum()

        # Microstructure: Amihud illiquidity, turnover shock, shadows, CLV
        illiq_daily = ret1.abs() / (amt_p / 1e8 + 1e-6)
        factors["amihud_illiq20"] = -np.log1p(
            illiq_daily.rolling(20, min_periods=20).mean().clip(lower=0.0)
        )
        amt5 = amt_p.rolling(5, min_periods=5).mean()
        amt20 = amt_p.rolling(20, min_periods=20).mean()
        factors["turnover_accel_5_20"] = -(amt5 / (amt20 + 1e-6) - 1.0)

        bar_range = (high_p - low_p).clip(lower=1e-6)
        upper_shadow = (high_p - np.maximum(open_p, close_p)).clip(lower=0.0) / bar_range
        factors["upper_shadow10"] = -upper_shadow.rolling(10, min_periods=10).mean()
        clv = ((close_p - low_p) - (high_p - close_p)) / bar_range
        factors["clv10"] = clv.rolling(10, min_periods=10).mean()

        neg_ret = ret1.where(ret1 < 0.0, 0.0)
        factors["downside_vol20"] = -np.sqrt((neg_ret**2).rolling(20, min_periods=20).mean())
        factors["neg_max_ret10"] = -ret1.rolling(10, min_periods=10).max()

        if benchmark_symbol in ret1.columns:
            bench_ret = ret1[benchmark_symbol]
        else:
            bench_ret = ret1.mean(axis=1)
        # Vectorized 60-day rolling beta against benchmark
        b_df = pd.DataFrame(
            np.broadcast_to(bench_ret.to_numpy(dtype=float)[:, None], ret1.shape),
            index=ret1.index,
            columns=ret1.columns,
        ).where(ret1.notna())
        r_m = ret1.where(b_df.notna())
        er = r_m.rolling(60, min_periods=40).mean()
        eb = b_df.rolling(60, min_periods=40).mean()
        erb = (r_m * b_df).rolling(60, min_periods=40).mean()
        vb = ((b_df * b_df).rolling(60, min_periods=40).mean() - eb * eb).clip(lower=0.0) + 1e-10
        factors["beta60"] = (erb - er * eb) / vb

    if feature_set in {
        "alpha36_enriched",
        "alpha48_nextgen",
        "alpha64_hf_microstructure",
        "alpha_v5_hf_fund",
        "alpha_v6_compact_smart",
        "alpha_v8_deep_elite",
    }:
        from qtrade.research.external_data_enrichment import (
            build_causal_macro_style_table,
            build_pit_industry_matrix,
            build_sw_l1_official_features,
        )

        ext = external_context or {}
        pit_df = ext.get("pit_industry_df")
        sw_idx_df = ext.get("sw_l1_index_df")
        yield_df = ext.get("macro_yield_df")
        etf_19_df = ext.get("etf_19_df")

        high_max60 = high_p.rolling(60, min_periods=40).max()
        factors["high60_proximity"] = close_p / (high_max60 + 1e-12) - 1.0

        ret5_stock = close_p / close_p.shift(5) - 1.0
        ma20_ref = close_p.rolling(20, min_periods=20).mean()
        above_ma20_df = (close_p >= ma20_ref).where(close_p.notna() & ma20_ref.notna())

        if pit_df is not None and not pit_df.empty:
            pit_mat = build_pit_industry_matrix(close_p.index, close_p.columns, pit_df)
        else:
            pit_mat = pd.DataFrame("UNASSIGNED", index=close_p.index, columns=close_p.columns)

        pit_vals = pit_mat.to_numpy(dtype=str)
        unique_inds = sorted({str(x) for x in np.unique(pit_vals)})
        ind_to_id = {code: idx_i for idx_i, code in enumerate(unique_inds)}
        ind_id_arr = np.vectorize(ind_to_id.get, otypes=[np.int32])(pit_vals)

        n_t, n_s = close_p.shape
        n_k = len(unique_inds)
        r5_np = ret5_stock.to_numpy(dtype=float)
        r20_np = factors["momentum20"].to_numpy(dtype=float)
        abv_np = above_ma20_df.to_numpy(dtype=float)
        amt5_np = amt_p.rolling(5, min_periods=3).mean().to_numpy(dtype=float)
        amt20_np = amt_p.rolling(20, min_periods=10).mean().to_numpy(dtype=float)

        cs_ind_r5 = np.full((n_t, n_k), np.nan, dtype=float)
        cs_ind_r20 = np.full((n_t, n_k), np.nan, dtype=float)
        cs_ind_br = np.full((n_t, n_k), 0.5, dtype=float)
        cs_ind_amt = np.zeros((n_t, n_k), dtype=float)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            with np.errstate(invalid="ignore", divide="ignore"):
                for k_idx in range(n_k):
                    mask_k = ind_id_arr == k_idx
                    if not mask_k.any():
                        continue
                    cs_ind_r5[:, k_idx] = np.nanmean(np.where(mask_k, r5_np, np.nan), axis=1)
                    cs_ind_r20[:, k_idx] = np.nanmean(np.where(mask_k, r20_np, np.nan), axis=1)
                    br_m = np.nanmean(np.where(mask_k, abv_np, np.nan), axis=1)
                    cs_ind_br[:, k_idx] = np.where(np.isfinite(br_m), br_m, 0.5)
                    s_a5 = np.nansum(np.where(mask_k, amt5_np, 0.0), axis=1)
                    s_a20 = np.nansum(np.where(mask_k, amt20_np, 0.0), axis=1)
                    cs_ind_amt[:, k_idx] = np.log((s_a5 + 1.0) / (s_a20 + 1.0))

        if (
            pit_df is not None
            and not pit_df.empty
            and sw_idx_df is not None
            and not sw_idx_df.empty
        ):
            off_sw = build_sw_l1_official_features(close_p.index, pit_df, sw_idx_df)
            off_r5 = off_sw["ret5"].reindex(columns=unique_inds).to_numpy(dtype=float)
            off_r20 = off_sw["ret20"].reindex(columns=unique_inds).to_numpy(dtype=float)
            off_amt = off_sw["amt_accel"].reindex(columns=unique_inds).to_numpy(dtype=float)
            use_r5 = np.where(np.isfinite(off_r5), off_r5, cs_ind_r5)
            use_r20 = np.where(np.isfinite(off_r20), off_r20, cs_ind_r20)
            use_amt = np.where(np.isfinite(off_amt), off_amt, cs_ind_amt)
        else:
            use_r5, use_r20, use_amt = cs_ind_r5, cs_ind_r20, cs_ind_amt

        ind_m5_mat = np.take_along_axis(use_r5, ind_id_arr, axis=1)
        ind_m20_mat = np.take_along_axis(use_r20, ind_id_arr, axis=1)
        ind_br_mat = np.take_along_axis(cs_ind_br, ind_id_arr, axis=1)
        ind_amt_mat = np.take_along_axis(use_amt, ind_id_arr, axis=1)

        factors["ind_mom5"] = pd.DataFrame(ind_m5_mat, index=close_p.index, columns=close_p.columns)
        factors["ind_mom20"] = pd.DataFrame(
            ind_m20_mat, index=close_p.index, columns=close_p.columns
        )
        factors["rel_ind_rev5"] = factors["ind_mom5"] - ret5_stock
        factors["rel_ind_mom20"] = factors["momentum20"] - factors["ind_mom20"]
        factors["ind_breadth20"] = pd.DataFrame(
            ind_br_mat, index=close_p.index, columns=close_p.columns
        )
        factors["ind_amt_accel"] = pd.DataFrame(
            ind_amt_mat, index=close_p.index, columns=close_p.columns
        )

        def _cs_z_frame(f_df: pd.DataFrame) -> pd.DataFrame:
            m_row = f_df.mean(axis=1)
            s_row = f_df.std(axis=1, ddof=0) + 1e-8
            return f_df.sub(m_row, axis=0).div(s_row, axis=0).clip(-3.5, 3.5)

        macro_tbl = build_causal_macro_style_table(
            close_p.index, yield_df=yield_df, etf_19_df=etf_19_df
        )
        mkt_breadth20 = above_ma20_df.mean(axis=1).fillna(0.5)

        z_liq = _cs_z_frame(factors["liquidity_amount20"])
        z_lv = _cs_z_frame(factors["lowvol20"])
        z_b60 = _cs_z_frame(factors["beta60"])
        z_sm20 = _cs_z_frame(factors["sharpe_mom20"])

        small_reg = (macro_tbl["small_vs_large_20"] / 0.05).clip(-2.0, 2.0)
        div_reg = (macro_tbl["div_vs_growth_20"] / 0.05).clip(-2.0, 2.0)
        rate_drop_reg = (-macro_tbl["cn_10y_chg20_bp"] / 15.0).clip(-2.0, 2.0)
        breadth_reg = ((mkt_breadth20 - 0.50) * 2.0).clip(-1.0, 1.0)
        spread_reg = (-macro_tbl["cn_us_spread_chg20_bp"] / 20.0).clip(-2.0, 2.0)

        factors["size_x_small_spread"] = (-z_liq).mul(small_reg, axis=0)
        factors["lowvol_x_div_spread"] = z_lv.mul(div_reg, axis=0)
        factors["lowvol_x_rate_drop"] = z_lv.mul(rate_drop_reg, axis=0)
        factors["beta_x_mkt_breadth"] = z_b60.mul(breadth_reg, axis=0)
        factors["mom_x_rate_spread"] = z_sm20.mul(spread_reg, axis=0)

        if feature_set in {
            "alpha48_nextgen",
            "alpha64_hf_microstructure",
            "alpha_v5_hf_fund",
            "alpha_v6_compact_smart",
            "alpha_v8_deep_elite",
        }:
            raw_close_p = (
                df.pivot(index="datetime", columns="symbol", values="raw_close").astype(float)
                if "raw_close" in df.columns
                else close_p
            )
            adj_fac = close_p / raw_close_p.where(raw_close_p > 0)
            hfq_vwap = (amt_p / vol_p.where(vol_p > 0)) * adj_fac
            vwap_gap = (close_p / hfq_vwap.where(hfq_vwap > 0) - 1.0).clip(-0.12, 0.12)
            factors["vwap_close_drift10"] = vwap_gap.rolling(10, min_periods=7).mean()
            factors["amt_stability20"] = -(
                amt_p.rolling(20, min_periods=15).std(ddof=1)
                / (amt_p.rolling(20, min_periods=15).mean() + 1e-6)
            )

            resid_ret1 = ret1 - factors["beta60"].clip(-1.0, 3.0) * b_df
            idio_std20 = resid_ret1.rolling(20, min_periods=15).std(ddof=1)
            factors["idio_vol20"] = -idio_std20
            factors["resid_mom20"] = resid_ret1.rolling(20, min_periods=15).sum() / (
                (idio_std20 + 1e-6) * math.sqrt(20.0)
            )

            up_d = (ret1 > 0.0005).where(ret1.notna()).rolling(20, min_periods=15).mean()
            dn_d = (ret1 < -0.0005).where(ret1.notna()).rolling(20, min_periods=15).mean()
            factors["info_discrete20"] = np.sign(factors["momentum20"]) * (up_d - dn_d)

            up_amt = amt_p.where(ret1 > 0.0, 0.0).rolling(20, min_periods=15).sum()
            dn_amt = amt_p.where(ret1 < 0.0, 0.0).rolling(20, min_periods=15).sum()
            factors["up_down_vol_asym20"] = np.log((up_amt + 1e5) / (dn_amt + 1e5))

            amp1 = (high_p - low_p).clip(lower=0.0) / close_p.where(close_p > 0)
            factors["amp_compress_5_20"] = -(
                amp1.rolling(5, min_periods=4).mean()
                / (amp1.rolling(20, min_periods=15).mean() + 1e-6)
            )
            factors["overnight_rev20"] = -overnight_ret.rolling(20, min_periods=15).sum()
            factors["intraday_sharpe20"] = intraday_ret.rolling(20, min_periods=15).mean() / (
                intraday_ret.rolling(20, min_periods=15).std(ddof=1) + 1e-6
            )
            high_max120 = high_p.rolling(120, min_periods=40).max()
            factors["high120_proximity"] = close_p / (high_max120 + 1e-12) - 1.0
            factors["mom_60_20"] = close_p.shift(20) / close_p.shift(60) - 1.0

            m60_np = factors["momentum60"].to_numpy(dtype=float)
            cs_ind_m60 = np.zeros((n_t, n_k), dtype=float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                for k_i in range(n_k):
                    mk = ind_id_arr == k_i
                    if mk.any():
                        vals_k = np.nanmean(np.where(mk, m60_np, np.nan), axis=1)
                        cs_ind_m60[:, k_i] = np.where(np.isfinite(vals_k), vals_k, 0.0)
            factors["ind_mom60"] = pd.DataFrame(
                np.take_along_axis(cs_ind_m60, ind_id_arr, axis=1),
                index=close_p.index,
                columns=close_p.columns,
            )

            if feature_set in {
                "alpha64_hf_microstructure",
                "alpha_v5_hf_fund",
                "alpha_v6_compact_smart",
                "alpha_v8_deep_elite",
            }:
                hf_src = ext.get("hf_factors_df")
                hf_lookup: pd.DataFrame | None = None
                if isinstance(hf_src, pd.DataFrame) and not hf_src.empty:
                    hf_work = hf_src.copy()
                    d_col = "datetime" if "datetime" in hf_work.columns else "date"
                    hf_work["datetime"] = pd.to_datetime(hf_work[d_col]).dt.normalize()
                    hf_lookup = hf_work.drop_duplicates(
                        subset=["datetime", "symbol"], keep="last"
                    )

                zero_grid = pd.DataFrame(0.0, index=close_p.index, columns=close_p.columns)
                target_hf_cols = (
                    HF8_ELITE_NAMES
                    if feature_set
                    in {"alpha_v5_hf_fund", "alpha_v6_compact_smart", "alpha_v8_deep_elite"}
                    else HF16_FACTOR_NAMES
                )
                for hf_col in target_hf_cols:
                    if hf_col in df.columns:
                        piv = (
                            df.pivot(index="datetime", columns="symbol", values=hf_col)
                            .reindex(index=close_p.index, columns=close_p.columns)
                            .astype(float)
                        )
                        factors[hf_col] = (
                            0.5 * piv.rolling(5, min_periods=1).mean()
                            + 0.5 * piv.rolling(20, min_periods=1).mean()
                        )
                    elif hf_lookup is not None and hf_col in hf_lookup.columns:
                        piv = (
                            hf_lookup.pivot(index="datetime", columns="symbol", values=hf_col)
                            .reindex(index=close_p.index, columns=close_p.columns)
                            .astype(float)
                        )
                        factors[hf_col] = (
                            0.5 * piv.rolling(5, min_periods=1).mean()
                            + 0.5 * piv.rolling(20, min_periods=1).mean()
                        )
                    else:
                        factors[hf_col] = zero_grid

            if feature_set in {"alpha_v5_hf_fund", "alpha_v6_compact_smart", "alpha_v8_deep_elite"}:
                ind_src = ext.get("stock_indicator_df")
                zero_grid = pd.DataFrame(0.0, index=close_p.index, columns=close_p.columns)
                if isinstance(ind_src, pd.DataFrame) and not ind_src.empty:
                    ind_work = ind_src.copy()
                    d_col = "datetime" if "datetime" in ind_work.columns else "date"
                    ind_work["datetime"] = pd.to_datetime(ind_work[d_col]).dt.normalize()
                    ind_work = ind_work.drop_duplicates(
                        subset=["datetime", "symbol"], keep="last"
                    )

                    def _piv_ind(col_name: str) -> pd.DataFrame:
                        if col_name not in ind_work.columns:
                            return pd.DataFrame(
                                np.nan, index=close_p.index, columns=close_p.columns
                            )
                        return (
                            ind_work.pivot(index="datetime", columns="symbol", values=col_name)
                            .reindex(index=close_p.index, columns=close_p.columns)
                            .astype(float)
                        )

                    pe_p = _piv_ind("pe_ttm")
                    pb_p = _piv_ind("pb")
                    ps_p = _piv_ind("ps_ttm")
                    dv_p = _piv_ind("dv_ttm")
                    tf_p = _piv_ind("turnover_rate_f")
                    vr_p = _piv_ind("volume_ratio")
                    lcmv_p = _piv_ind("log_cmv")

                    factors["fund_ep_ttm"] = (1.0 / pe_p.where(pe_p > 0.0)).fillna(0.0).where(
                        pe_p.notna()
                    )
                    factors["fund_bp"] = (1.0 / pb_p.where(pb_p > 0.0)).fillna(0.0).where(
                        pb_p.notna()
                    )
                    factors["fund_sp_ttm"] = (1.0 / ps_p.where(ps_p > 0.0)).fillna(0.0).where(
                        ps_p.notna()
                    )
                    factors["fund_dv_ttm"] = dv_p.clip(lower=0.0, upper=25.0)
                    tf20 = tf_p.clip(lower=0.0).rolling(20, min_periods=3).mean()
                    tf5 = tf_p.clip(lower=0.0).rolling(5, min_periods=2).mean()
                    factors["fund_neg_turnover_f20"] = -np.log1p(tf20)
                    factors["fund_turnover_f_shock"] = -(tf5 / (tf20 + 1e-4) - 1.0).clip(-3.0, 5.0)
                    factors["fund_neg_vol_ratio5"] = -np.log1p(
                        vr_p.clip(lower=0.0).rolling(5, min_periods=2).mean()
                    )
                    factors["fund_neg_log_cmv"] = -lcmv_p
                else:
                    for f_col in FUND8_INDICATOR_NAMES:
                        factors[f_col] = zero_grid

            if feature_set in {"alpha_v6_compact_smart", "alpha_v8_deep_elite"}:
                hf2_src = ext.get("hf2_factors_df")
                hf2_lookup: pd.DataFrame | None = None
                if isinstance(hf2_src, pd.DataFrame) and not hf2_src.empty:
                    hf2_work = hf2_src.copy()
                    d_col = "datetime" if "datetime" in hf2_work.columns else "date"
                    hf2_work["datetime"] = pd.to_datetime(hf2_work[d_col]).dt.normalize()
                    hf2_lookup = hf2_work.drop_duplicates(
                        subset=["datetime", "symbol"], keep="last"
                    )
                zero_grid = pd.DataFrame(0.0, index=close_p.index, columns=close_p.columns)
                for h2_col in HF2_SMART_NAMES:
                    if hf2_lookup is not None and h2_col in hf2_lookup.columns:
                        piv = (
                            hf2_lookup.pivot(index="datetime", columns="symbol", values=h2_col)
                            .reindex(index=close_p.index, columns=close_p.columns)
                            .astype(float)
                        )
                        factors[h2_col] = (
                            0.5 * piv.rolling(5, min_periods=1).mean()
                            + 0.5 * piv.rolling(20, min_periods=1).mean()
                        )
                    else:
                        factors[h2_col] = zero_grid

    if feature_set == "native9":
        selected_names = NATIVE9_FACTORS
    elif feature_set == "alpha24_micro":
        selected_names = ALPHA24_FACTORS
    elif feature_set == "alpha36_enriched":
        selected_names = ALPHA36_FACTORS
    elif feature_set == "alpha64_hf_microstructure":
        selected_names = ALPHA64_HF_FACTORS
    elif feature_set == "alpha_v5_hf_fund":
        selected_names = ALPHA64_V5_HF_FUND_FACTORS
    elif feature_set == "alpha_v6_compact_smart":
        selected_names = ALPHA48_V6_COMPACT_SMART_FACTORS
    elif feature_set == "alpha_v8_deep_elite":
        selected_names = ALPHA51_V8_DEEP_ELITE_FACTORS
    else:
        selected_names = ALPHA48_FACTORS
    multi_idx = pd.MultiIndex.from_product(
        [close_p.index, close_p.columns],
        names=["datetime", "symbol"],
    )
    out_dtype = np.float32 if len(multi_idx) > 1_000_000 else float
    stacked = pd.DataFrame(
        {name: factors[name].to_numpy(dtype=out_dtype).ravel() for name in selected_names},
        index=multi_idx,
    )
    stacked = stacked.replace([np.inf, -np.inf], np.nan)
    stacked = stacked.dropna(how="all")
    return stacked.sort_index()


def preprocess_cross_section(
    factor_panel: pd.DataFrame,
    *,
    winsorize_mad: float = 3.0,
    neutralize: bool = True,
    industry_series: pd.Series | None = None,
) -> pd.DataFrame:
    """Apply per-session 3-MAD outlier clipping and industry + size neutralized rank blending.

    Preserves time-series volatility/regime level information (critical for tree splits
    in A-shares) and explicit sector-rotation/macro-interaction columns while bounding
    limit-move outliers and removing industry/size bias from stock-specific factors.
    """
    cols = list(factor_panel.columns)
    level_preserve = {
        "lowvol20",
        "lowvol10",
        "downside_vol20",
        "idio_vol20",
        "rsv20",
        "trend_r2_20",
        "clv10",
    }
    sector_or_macro_keep = {
        "ind_mom5",
        "ind_mom20",
        "ind_mom60",
        "ind_breadth20",
        "ind_amt_accel",
        "size_x_small_spread",
        "lowvol_x_div_spread",
        "lowvol_x_rate_drop",
        "beta_x_mkt_breadth",
        "mom_x_rate_spread",
    }
    preserve_mask = np.array([c in level_preserve for c in cols], dtype=bool)
    skip_ind_demean_mask = np.array([c in (level_preserve | sector_or_macro_keep) for c in cols])
    out_dtype = np.float32 if len(factor_panel) > 1_000_000 else float
    sorted_panel = (
        factor_panel if factor_panel.index.is_monotonic_increasing else factor_panel.sort_index()
    )
    ind_arr_all = (
        industry_series.reindex(sorted_panel.index).fillna("UNASSIGNED").to_numpy(dtype=str)
        if (industry_series is not None and neutralize)
        else None
    )

    def _transform_day(group: pd.DataFrame, day_inds: np.ndarray | None) -> pd.DataFrame:
        arr = group.to_numpy(dtype=float, copy=True)
        n_rows, n_cols = arr.shape
        if n_rows < 4:
            return pd.DataFrame(
                np.nan_to_num(arr, nan=0.0).astype(out_dtype), index=group.index, columns=cols
            )

        finite_any = np.isfinite(arr).any(axis=0)
        for j in range(n_cols):
            if not finite_any[j]:
                arr[:, j] = 0.0
                continue
            col_j = arr[:, j]
            med = float(np.nanmedian(col_j))
            mad = float(np.nanmedian(np.abs(col_j - med))) * 1.4826
            scale = mad if np.isfinite(mad) and mad > 1e-10 else float(np.nanstd(col_j))
            if np.isfinite(scale) and scale > 1e-10:
                arr[:, j] = np.clip(col_j, med - winsorize_mad * scale, med + winsorize_mad * scale)
            nan_mask = ~np.isfinite(arr[:, j])
            if nan_mask.any():
                arr[nan_mask, j] = med
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

        ind_groups: list[np.ndarray] = []
        if day_inds is not None:
            for u_code in np.unique(day_inds):
                if u_code == "UNASSIGNED":
                    continue
                idx_g = np.flatnonzero(day_inds == u_code)
                if len(idx_g) >= 3:
                    ind_groups.append(idx_g)

        out = arr.copy()
        size_idx = (
            cols.index("liquidity_amount20")
            if ("liquidity_amount20" in cols and neutralize)
            else None
        )
        design = None
        pinv = None
        if size_idx is not None and n_rows >= 8 and float(np.std(arr[:, size_idx])) > 1e-8:
            s_col = arr[:, size_idx]
            s_std = (s_col - float(np.mean(s_col))) / (float(np.std(s_col)) + 1e-8)
            design = np.column_stack([np.ones(n_rows), s_std])
            pinv = np.linalg.pinv(design)

        for j in range(n_cols):
            if preserve_mask[j] or j == size_idx:
                continue
            col = arr[:, j].copy()
            if ind_groups and not skip_ind_demean_mask[j]:
                for idx_g in ind_groups:
                    col[idx_g] -= float(np.mean(col[idx_g]))
            if design is not None and pinv is not None:
                col = col - design @ (pinv @ col)
            std = float(np.std(col))
            if not finite_any[j] or std <= 1e-10:
                out[:, j] = 0.0
                continue
            z = (col - float(np.mean(col))) / (std + 1e-8)
            order = np.argsort(np.argsort(col))
            rank_norm = (order / max(n_rows - 1, 1) - 0.5) * 2.0
            out[:, j] = 0.65 * z + 0.35 * rank_norm
        return pd.DataFrame(out.astype(out_dtype), index=group.index, columns=cols)

    parts: list[pd.DataFrame] = []
    offset = 0
    for _, frame in sorted_panel.groupby(level="datetime", sort=False):
        cnt = len(frame)
        d_slice = ind_arr_all[offset : offset + cnt] if ind_arr_all is not None else None
        parts.append(_transform_day(frame, d_slice))
        offset += cnt
    return pd.concat(parts).sort_index()


def compute_forward_labels(
    market_df: pd.DataFrame,
    *,
    horizon_sessions: int = 5,
    mode: Literal["close_to_close_1d", "open_to_open_horizon", "open_to_open_vol_adjusted"] = (
        "open_to_open_vol_adjusted"
    ),
) -> pd.DataFrame:
    """Build forward labels with explicit maturity timestamps to enforce purge/embargo.

    Returns a DataFrame indexed by ``(datetime, symbol)`` with columns:
    ``raw_label``, ``cs_label``, ``exit_datetime``.
    """
    df = market_df.copy()
    df["datetime"] = pd.to_datetime(df["date"])
    df = df.sort_values(["datetime", "symbol"]).drop_duplicates(["datetime", "symbol"])

    open_p = df.pivot(index="datetime", columns="symbol", values="hfq_open").astype(float)
    close_p = df.pivot(index="datetime", columns="symbol", values="hfq_close").astype(float)
    sessions = list(close_p.index)

    if mode == "close_to_close_1d":
        raw_ret = close_p.shift(-1) / close_p - 1.0
        maturity_offset = 1
    else:
        entry_open = open_p.shift(-1)
        exit_open = open_p.shift(-(1 + horizon_sessions))
        raw_ret = exit_open / entry_open - 1.0
        maturity_offset = 1 + horizon_sessions
        if mode == "open_to_open_vol_adjusted":
            daily_ret = close_p / close_p.shift(1) - 1.0
            causal_vol = daily_ret.rolling(20, min_periods=10).std(ddof=1).clip(lower=0.008)
            raw_ret = raw_ret / (causal_vol * math.sqrt(horizon_sessions))

    exit_dates = [
        sessions[i + maturity_offset] if i + maturity_offset < len(sessions) else pd.NaT
        for i in range(len(sessions))
    ]
    exit_series = pd.Series(exit_dates, index=close_p.index, name="exit_datetime")

    # Cross-sectional z-score of forward labels within each session
    mean_cs = raw_ret.mean(axis=1)
    std_cs = raw_ret.std(axis=1, ddof=1).replace(0.0, np.nan)
    cs_ret = raw_ret.sub(mean_cs, axis=0).div(std_cs + 1e-8, axis=0).clip(-4.0, 4.0)

    multi_idx = pd.MultiIndex.from_product(
        [close_p.index, close_p.columns],
        names=["datetime", "symbol"],
    )
    out = pd.DataFrame(
        {
            "raw_label": raw_ret.to_numpy(dtype=float).ravel(),
            "cs_label": cs_ret.to_numpy(dtype=float).ravel(),
        },
        index=multi_idx,
    )
    out["exit_datetime"] = exit_series.reindex(out.index.get_level_values("datetime")).to_numpy()
    return out


def causal_score_ema(scores: pd.Series, span: int = 1) -> pd.Series:
    """Apply strictly causal time-series EMA smoothing to daily cross-sectional scores."""
    if span <= 1 or scores.empty:
        return scores
    wide = scores.unstack("symbol").sort_index()
    smoothed = wide.ewm(span=span, min_periods=1, adjust=False).mean()
    m = smoothed.mean(axis=1)
    sd = smoothed.std(axis=1).fillna(0.0) + 1e-8
    normed = smoothed.sub(m, axis=0).div(sd, axis=0)
    return normed.stack("symbol", future_stack=True).dropna().sort_index().rename("score")


def blend_cross_architecture_scores(
    scores_a: pd.Series,
    scores_b: pd.Series,
    *,
    weight_a: float = 0.50,
    ema_span: int = 1,
) -> pd.Series:
    """Causally z-score and blend two cross-sectional signal streams with optional causal EMA."""
    common_ts = max(
        scores_a.index.get_level_values("datetime").min(),
        scores_b.index.get_level_values("datetime").min(),
    )
    sa = scores_a.loc[scores_a.index.get_level_values("datetime") >= common_ts]
    sb = scores_b.loc[scores_b.index.get_level_values("datetime") >= common_ts]
    ga = sa.groupby(level="datetime")
    za = (sa - ga.transform("mean")) / (ga.transform("std").fillna(0.0) + 1e-8)
    gb = sb.groupby(level="datetime")
    zb = (sb - gb.transform("mean")) / (gb.transform("std").fillna(0.0) + 1e-8)
    raw = (weight_a * za + (1.0 - weight_a) * zb).dropna()
    gr = raw.groupby(level="datetime")
    blended = ((raw - gr.transform("mean")) / (gr.transform("std").fillna(0.0) + 1e-8)).rename(
        "score"
    )
    return causal_score_ema(blended, span=ema_span) if ema_span > 1 else blended


class WalkForwardSignalEngine:
    """Leakage-free walk-forward model trainer using QTrade's WalkForwardConfig."""

    def __init__(self, config: SignalEngineConfig) -> None:
        self.config = config

    def generate_signals(
        self,
        market_df: pd.DataFrame,
        *,
        benchmark_symbol: str,
        tradable_symbols: list[str],
        external_context: dict[str, Any] | None = None,
    ) -> tuple[pd.Series, dict[str, float]]:
        assert_simulation_safety()
        raw_factors = compute_factor_panel(
            market_df,
            benchmark_symbol=benchmark_symbol,
            feature_set=self.config.feature_set,
            external_context=external_context,
        )
        # Exclude pure benchmark index/defensive proxy if non-equity, keep tradable pool
        raw_factors = raw_factors.loc[
            raw_factors.index.get_level_values("symbol").isin(tradable_symbols)
        ]
        # Respect upstream causal score_eligible mask when present (excludes ST, halted,
        # recent IPOs, and overlap HFQ-quarantined observations before cross-sectional ranking)
        if "score_eligible" in market_df.columns:
            elig_rows = market_df.loc[
                market_df["score_eligible"].fillna(False).astype(bool), ["date", "symbol"]
            ]
            elig_idx = pd.MultiIndex.from_arrays(
                [pd.to_datetime(elig_rows["date"]), elig_rows["symbol"]],
                names=["datetime", "symbol"],
            )
            raw_factors = raw_factors.loc[raw_factors.index.isin(elig_idx)]
        # Require full 61-session warmup so 60-day factors are populated
        core_cols = (
            list(ALPHA36_FACTORS)
            if self.config.feature_set
            in {
                "alpha48_nextgen",
                "alpha64_hf_microstructure",
                "alpha_v5_hf_fund",
                "alpha_v6_compact_smart",
                "alpha_v8_deep_elite",
            }
            else list(raw_factors.columns)
        )
        valid_rows = raw_factors[core_cols].notna().sum(axis=1) >= len(core_cols)
        raw_factors = raw_factors.loc[valid_rows]

        ind_series: pd.Series | None = None
        if self.config.industry_neutralize and external_context is not None:
            pit_df = external_context.get("pit_industry_df")
            if pit_df is not None and not pit_df.empty:
                from qtrade.research.external_data_enrichment import build_pit_industry_matrix

                u_dts = pd.DatetimeIndex(
                    sorted(raw_factors.index.get_level_values("datetime").unique())
                )
                u_syms = pd.Index(sorted(raw_factors.index.get_level_values("symbol").unique()))
                pit_m = build_pit_industry_matrix(u_dts, u_syms, pit_df)
                m_idx = pd.MultiIndex.from_product([u_dts, u_syms], names=["datetime", "symbol"])
                ind_series = pd.Series(pit_m.to_numpy(dtype=str).ravel(), index=m_idx)

        features = (
            preprocess_cross_section(
                raw_factors,
                winsorize_mad=self.config.winsorize_mad,
                neutralize=self.config.cross_sectional_neutralize,
                industry_series=ind_series,
            )
            if self.config.cross_sectional_neutralize
            else raw_factors.fillna(0.0)
        )
        labels = compute_forward_labels(
            market_df,
            horizon_sessions=self.config.label_horizon_sessions,
            mode=self.config.label_mode,
        )
        joined = features.join(labels, how="inner")
        if self.config.secondary_horizon_sessions is not None:
            labels2 = compute_forward_labels(
                market_df,
                horizon_sessions=self.config.secondary_horizon_sessions,
                mode=self.config.label_mode,
            ).rename(
                columns={
                    "raw_label": "raw_label_2",
                    "cs_label": "cs_label_2",
                    "exit_datetime": "exit_datetime_2",
                }
            )
            joined = joined.join(labels2, how="left")
        if "train_eligible" in market_df.columns:
            tr_df = (
                market_df[["date", "symbol", "train_eligible"]]
                .assign(datetime=pd.to_datetime(market_df["date"]))
                .drop_duplicates(["datetime", "symbol"])
                .set_index(["datetime", "symbol"])
            )
            joined["train_eligible"] = (
                tr_df["train_eligible"].reindex(joined.index).fillna(False).astype(bool)
            )
        else:
            joined["train_eligible"] = True
        feature_cols = list(features.columns)

        all_dates = sorted({ts.date() for ts in joined.index.get_level_values("datetime").unique()})
        embargo = (
            1
            if self.config.label_mode == "close_to_close_1d"
            else self.config.label_horizon_sessions + 1
        )
        wf_config = WalkForwardConfig(
            train_sessions=self.config.train_sessions,
            validation_sessions=self.config.validation_sessions,
            test_sessions=self.config.step_sessions,
            step_sessions=self.config.step_sessions,
            embargo_sessions=embargo,
            expanding_train=(self.config.refit_mode == "expanding_walk_forward"),
        )
        splits = list(build_walk_forward_splits(all_dates, wf_config))
        # Cover any trailing remainder sessions after the last full test block
        last_test_end = splits[-1].test_end
        trailing_dates = [d for d in all_dates if d > last_test_end]

        predictions: list[pd.Series] = []
        importance_accum = np.zeros(len(feature_cols), dtype=float)
        fit_count = 0
        cached_models: tuple[Any, Any] | None = None
        cached_models_2: tuple[Any, Any] | None = None

        segments: list[tuple[date, date, date, date, date, date]] = [
            (
                sp.train_start,
                sp.train_end,
                sp.validation_start,
                sp.validation_end,
                sp.test_start,
                sp.test_end,
            )
            for sp in splits
        ]
        if trailing_dates:
            sp_last = splits[-1]
            segments.append(
                (
                    sp_last.train_start,
                    sp_last.validation_end,
                    sp_last.validation_start,
                    sp_last.validation_end,
                    trailing_dates[0],
                    trailing_dates[-1],
                )
            )

        for idx, (tr_s, _tr_e, va_s, va_e, te_s, te_e) in enumerate(segments):
            dt_index = joined.index.get_level_values("datetime")
            te_mask = (dt_index >= pd.Timestamp(te_s)) & (dt_index <= pd.Timestamp(te_e))
            test_slice = joined.loc[te_mask]
            if test_slice.empty:
                continue

            should_fit = cached_models is None or self.config.refit_mode != "static_initial"
            if should_fit:
                fit_end = va_e
                cutoff_ts = pd.Timestamp(te_s)
                # Strict label-endpoint purge: exit_datetime must strictly precede test_start
                fit_mask = (
                    (dt_index >= pd.Timestamp(tr_s))
                    & (dt_index <= pd.Timestamp(fit_end))
                    & joined["train_eligible"]
                    & joined["cs_label"].notna()
                    & joined["exit_datetime"].notna()
                    & (pd.to_datetime(joined["exit_datetime"]) < cutoff_ts)
                )
                fit_slice = joined.loc[fit_mask]
                val_mask = (
                    (dt_index >= pd.Timestamp(va_s))
                    & (dt_index <= pd.Timestamp(va_e))
                    & joined["train_eligible"]
                    & joined["cs_label"].notna()
                    & joined["exit_datetime"].notna()
                    & (pd.to_datetime(joined["exit_datetime"]) < cutoff_ts)
                )
                val_slice = joined.loc[val_mask]
                cached_models, imp = self._fit_models(
                    fit_slice[feature_cols],
                    fit_slice["cs_label"],
                    val_slice[feature_cols] if len(val_slice) >= 30 else None,
                    val_slice["cs_label"] if len(val_slice) >= 30 else None,
                    seed_offset=idx,
                )
                if self.config.secondary_horizon_sessions is not None:
                    # Secondary medium-horizon head purges strictly by its own exit_datetime_2!
                    fit_mask_2 = (
                        (dt_index >= pd.Timestamp(tr_s))
                        & (dt_index <= pd.Timestamp(fit_end))
                        & joined["train_eligible"]
                        & joined["cs_label_2"].notna()
                        & joined["exit_datetime_2"].notna()
                        & (pd.to_datetime(joined["exit_datetime_2"]) < cutoff_ts)
                    )
                    val_mask_2 = (
                        (dt_index >= pd.Timestamp(va_s))
                        & (dt_index <= pd.Timestamp(va_e))
                        & joined["train_eligible"]
                        & joined["cs_label_2"].notna()
                        & joined["exit_datetime_2"].notna()
                        & (pd.to_datetime(joined["exit_datetime_2"]) < cutoff_ts)
                    )
                    fit_2 = joined.loc[fit_mask_2]
                    val_2 = joined.loc[val_mask_2]
                    if len(fit_2) >= 100:
                        cached_models_2, imp2 = self._fit_models(
                            fit_2[feature_cols],
                            fit_2["cs_label_2"],
                            val_2[feature_cols] if len(val_2) >= 30 else None,
                            val_2["cs_label_2"] if len(val_2) >= 30 else None,
                            seed_offset=idx + 1000,
                        )
                        w2 = self.config.secondary_horizon_weight
                        imp = (1.0 - w2) * imp + w2 * imp2
                importance_accum += imp
                fit_count += 1

            assert cached_models is not None
            pred_series = self._predict_scores(cached_models, test_slice[feature_cols])
            if cached_models_2 is not None and self.config.secondary_horizon_sessions is not None:
                pred_2 = self._predict_scores(cached_models_2, test_slice[feature_cols])
                w2 = self.config.secondary_horizon_weight
                g1 = pred_series.groupby(level="datetime")
                p1_z = (pred_series - g1.transform("mean")) / (
                    g1.transform("std").fillna(0.0) + 1e-8
                )
                g2 = pred_2.groupby(level="datetime")
                p2_z = (pred_2 - g2.transform("mean")) / (g2.transform("std").fillna(0.0) + 1e-8)
                pred_series = ((1.0 - w2) * p1_z + w2 * p2_z).rename("score")
            predictions.append(pred_series)

        full_scores = pd.concat(predictions).sort_index()
        full_scores = full_scores[~full_scores.index.duplicated(keep="first")]

        if (
            self.config.multi_memory_blend_weight > 0.0
            and self.config.recency_halflife_sessions is not None
        ):
            # Fit complementary long-memory (Flat L2) pass on the same preprocessed joined table
            flat_cfg = replace(
                self.config,
                recency_halflife_sessions=None,
                lgbm_loss="regression",
                multi_memory_blend_weight=0.0,
                score_ema_span=1,
                seed=self.config.seed + 5000,
            )
            flat_engine = WalkForwardSignalEngine(flat_cfg)
            flat_preds: list[pd.Series] = []
            flat_imp_acc = np.zeros(len(feature_cols), dtype=float)
            flat_m1: tuple[Any, Any] | None = None
            flat_m2: tuple[Any, Any] | None = None
            for idx, (tr_s, _tr_e, va_s, va_e, te_s, te_e) in enumerate(segments):
                dt_index = joined.index.get_level_values("datetime")
                test_slice = joined.loc[
                    (dt_index >= pd.Timestamp(te_s)) & (dt_index <= pd.Timestamp(te_e))
                ]
                if test_slice.empty:
                    continue
                if flat_m1 is None or flat_cfg.refit_mode != "static_initial":
                    cutoff_ts = pd.Timestamp(te_s)
                    f_m = (
                        (dt_index >= pd.Timestamp(tr_s))
                        & (dt_index <= pd.Timestamp(va_e))
                        & joined["train_eligible"]
                        & joined["cs_label"].notna()
                        & joined["exit_datetime"].notna()
                        & (pd.to_datetime(joined["exit_datetime"]) < cutoff_ts)
                    )
                    v_m = (
                        (dt_index >= pd.Timestamp(va_s))
                        & (dt_index <= pd.Timestamp(va_e))
                        & joined["train_eligible"]
                        & joined["cs_label"].notna()
                        & joined["exit_datetime"].notna()
                        & (pd.to_datetime(joined["exit_datetime"]) < cutoff_ts)
                    )
                    f_sl, v_sl = joined.loc[f_m], joined.loc[v_m]
                    flat_m1, f_imp = flat_engine._fit_models(
                        f_sl[feature_cols],
                        f_sl["cs_label"],
                        v_sl[feature_cols] if len(v_sl) >= 30 else None,
                        v_sl["cs_label"] if len(v_sl) >= 30 else None,
                        seed_offset=idx,
                    )
                    if flat_cfg.secondary_horizon_sessions is not None:
                        f_m2 = (
                            (dt_index >= pd.Timestamp(tr_s))
                            & (dt_index <= pd.Timestamp(va_e))
                            & joined["train_eligible"]
                            & joined["cs_label_2"].notna()
                            & joined["exit_datetime_2"].notna()
                            & (pd.to_datetime(joined["exit_datetime_2"]) < cutoff_ts)
                        )
                        v_m2 = (
                            (dt_index >= pd.Timestamp(va_s))
                            & (dt_index <= pd.Timestamp(va_e))
                            & joined["train_eligible"]
                            & joined["cs_label_2"].notna()
                            & joined["exit_datetime_2"].notna()
                            & (pd.to_datetime(joined["exit_datetime_2"]) < cutoff_ts)
                        )
                        f2, v2 = joined.loc[f_m2], joined.loc[v_m2]
                        if len(f2) >= 100:
                            flat_m2, f_imp2 = flat_engine._fit_models(
                                f2[feature_cols],
                                f2["cs_label_2"],
                                v2[feature_cols] if len(v2) >= 30 else None,
                                v2["cs_label_2"] if len(v2) >= 30 else None,
                                seed_offset=idx + 1000,
                            )
                            w2 = flat_cfg.secondary_horizon_weight
                            f_imp = (1.0 - w2) * f_imp + w2 * f_imp2
                    flat_imp_acc += f_imp
                assert flat_m1 is not None
                fp = flat_engine._predict_scores(flat_m1, test_slice[feature_cols])
                if flat_m2 is not None and flat_cfg.secondary_horizon_sessions is not None:
                    fp2 = flat_engine._predict_scores(flat_m2, test_slice[feature_cols])
                    w2 = flat_cfg.secondary_horizon_weight
                    gf1 = fp.groupby(level="datetime")
                    fp1_z = (fp - gf1.transform("mean")) / (gf1.transform("std").fillna(0.0) + 1e-8)
                    gf2 = fp2.groupby(level="datetime")
                    fp2_z = (fp2 - gf2.transform("mean")) / (
                        gf2.transform("std").fillna(0.0) + 1e-8
                    )
                    fp = ((1.0 - w2) * fp1_z + w2 * fp2_z).rename("score")
                flat_preds.append(fp)
            flat_scores = pd.concat(flat_preds).sort_index()
            flat_scores = flat_scores[~flat_scores.index.duplicated(keep="first")]
            ga = full_scores.groupby(level="datetime")
            za = (full_scores - ga.transform("mean")) / (ga.transform("std").fillna(0.0) + 1e-8)
            gb = flat_scores.groupby(level="datetime")
            zb = (flat_scores - gb.transform("mean")) / (gb.transform("std").fillna(0.0) + 1e-8)
            w_adapt = float(self.config.multi_memory_blend_weight)
            full_scores = (w_adapt * za + (1.0 - w_adapt) * zb).rename("score")
            importance_accum = w_adapt * importance_accum + (1.0 - w_adapt) * flat_imp_acc

        if self.config.score_ema_span > 1:
            full_scores = causal_score_ema(full_scores, span=self.config.score_ema_span)

        if fit_count > 0 and importance_accum.sum() > 0:
            norm_imp = importance_accum / importance_accum.sum()
            importances = {
                col: round(float(val), 6)
                for col, val in sorted(
                    zip(feature_cols, norm_imp, strict=True),
                    key=lambda item: -item[1],
                )
            }
        else:
            importances = {col: 0.0 for col in feature_cols}
        return full_scores, importances

    def _fit_models(
        self,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_val: pd.DataFrame | None,
        y_val: pd.Series | None,
        *,
        seed_offset: int,
    ) -> tuple[list[tuple[str, Any, float]], np.ndarray]:
        from sklearn.linear_model import Ridge

        np_dtype = np.float32 if len(x_train) > 500_000 else float
        x_np = np.nan_to_num(x_train.to_numpy(dtype=np_dtype), nan=0.0)
        y_np = y_train.to_numpy(dtype=np_dtype)
        xv = (
            np.nan_to_num(x_val.to_numpy(dtype=np_dtype), nan=0.0)
            if (x_val is not None and y_val is not None and len(x_val) >= 30)
            else None
        )
        yv = y_val.to_numpy(dtype=np_dtype) if xv is not None and y_val is not None else None

        sample_weight: np.ndarray | None = None
        if (
            self.config.recency_halflife_sessions is not None
            and len(x_train) > 0
            and isinstance(x_train.index, pd.MultiIndex)
            and "datetime" in x_train.index.names
        ):
            dts = x_train.index.get_level_values("datetime")
            age_cal_days = (dts.max() - dts).days.to_numpy(dtype=np_dtype)
            halflife_cal = float(self.config.recency_halflife_sessions) * 1.45
            sample_weight = np.power(0.5, age_cal_days / halflife_cal).astype(np_dtype)

        fam = self.config.model_family
        is_baseline_1d = self.config.label_mode == "close_to_close_1d"
        fitted: list[tuple[str, Any, float]] = []
        imp_parts: list[tuple[np.ndarray, float]] = []

        if fam in {"lgbm", "lgbm_ridge_ensemble", "lgbm_xgb_cat_ridge"}:
            w_lgb = 1.0 if fam == "lgbm" else (0.55 if fam == "lgbm_ridge_ensemble" else 0.30)
            try:
                import lightgbm as lgb

                params: dict[str, Any] = {
                    "objective": "regression" if is_baseline_1d else self.config.lgbm_loss,
                    "learning_rate": 0.05 if is_baseline_1d else 0.03,
                    "num_leaves": 31 if is_baseline_1d else 15,
                    "max_depth": 6 if is_baseline_1d else 4,
                    "min_child_samples": 30 if is_baseline_1d else 45,
                    "subsample": 0.8,
                    "subsample_freq": 1,
                    "colsample_bytree": 0.8 if is_baseline_1d else 0.65,
                    "reg_alpha": 0.0 if is_baseline_1d else 1.0,
                    "reg_lambda": 1.0 if is_baseline_1d else 5.0,
                    "n_estimators": (
                        240
                        if self.config.feature_set
                        in {"alpha48_nextgen", "alpha64_hf_microstructure", "alpha_v5_hf_fund"}
                        else 220
                    ),
                    "random_state": self.config.seed + seed_offset,
                    "n_jobs": -1,
                    "verbose": -1,
                }
                if not is_baseline_1d and self.config.lgbm_loss == "huber":
                    params["alpha"] = 1.35
                lgb_model: Any = lgb.LGBMRegressor(**params)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if xv is not None and yv is not None:
                        lgb_model.fit(
                            x_np,
                            y_np,
                            sample_weight=sample_weight,
                            eval_set=[(xv, yv)],
                            callbacks=[lgb.early_stopping(25, verbose=False)],
                        )
                    else:
                        lgb_model.fit(x_np, y_np, sample_weight=sample_weight)
                lgb_imp = np.asarray(lgb_model.feature_importances_, dtype=float)
            except (ImportError, OSError):
                from sklearn.ensemble import HistGradientBoostingRegressor

                lgb_model = HistGradientBoostingRegressor(
                    learning_rate=0.05 if is_baseline_1d else 0.03,
                    max_leaf_nodes=31 if is_baseline_1d else 15,
                    max_depth=6 if is_baseline_1d else 4,
                    min_samples_leaf=30 if is_baseline_1d else 45,
                    l2_regularization=1.0 if is_baseline_1d else 5.0,
                    max_iter=200,
                    early_stopping=True,
                    random_state=self.config.seed + seed_offset,
                )
                lgb_model.fit(x_np, y_np, sample_weight=sample_weight)
                lgb_imp = np.nan_to_num(
                    np.array(
                        [
                            abs(float(np.corrcoef(x_np[:, j], y_np)[0, 1]))
                            for j in range(x_np.shape[1])
                        ]
                    ),
                    nan=0.0,
                )
            fitted.append(("lgbm", lgb_model, w_lgb))
            imp_parts.append((lgb_imp, w_lgb))

        if fam in {"xgb_ridge_ensemble", "lgbm_xgb_cat_ridge"}:
            w_xgb = 0.55 if fam == "xgb_ridge_ensemble" else 0.25
            try:
                import xgboost as xgb

                xgb_obj = (
                    "reg:pseudohubererror"
                    if (not is_baseline_1d and self.config.lgbm_loss == "huber")
                    else "reg:squarederror"
                )
                xgb_model = xgb.XGBRegressor(
                    objective=xgb_obj,
                    tree_method="hist",
                    learning_rate=0.03,
                    max_depth=4,
                    min_child_weight=45,
                    subsample=0.8,
                    colsample_bytree=0.65,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    n_estimators=240,
                    early_stopping_rounds=25 if xv is not None else None,
                    random_state=self.config.seed + seed_offset + 17,
                    n_jobs=-1,
                    verbosity=0,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if xv is not None and yv is not None:
                        xgb_model.fit(
                            x_np,
                            y_np,
                            sample_weight=sample_weight,
                            eval_set=[(xv, yv)],
                            verbose=False,
                        )
                    else:
                        xgb_model.fit(x_np, y_np, sample_weight=sample_weight, verbose=False)
                fitted.append(("xgb", xgb_model, w_xgb))
                imp_parts.append((np.asarray(xgb_model.feature_importances_, dtype=float), w_xgb))
            except (ImportError, OSError):
                pass

        if fam in {"catboost_ridge_ensemble", "lgbm_xgb_cat_ridge"}:
            w_cat = 0.55 if fam == "catboost_ridge_ensemble" else 0.25
            try:
                from catboost import CatBoostRegressor

                cb_loss = (
                    "Huber:delta=1.35"
                    if (not is_baseline_1d and self.config.lgbm_loss == "huber")
                    else "RMSE"
                )
                cb_model = CatBoostRegressor(
                    loss_function=cb_loss,
                    learning_rate=0.04,
                    depth=5,
                    l2_leaf_reg=6.0,
                    iterations=320,
                    random_seed=self.config.seed + seed_offset + 31,
                    thread_count=-1,
                    verbose=False,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if xv is not None and yv is not None:
                        cb_model.fit(
                            x_np,
                            y_np,
                            sample_weight=sample_weight,
                            eval_set=(xv, yv),
                            early_stopping_rounds=30,
                            verbose=False,
                        )
                    else:
                        cb_model.fit(x_np, y_np, sample_weight=sample_weight, verbose=False)
                fitted.append(("catboost", cb_model, w_cat))
                cb_imp = np.asarray(cb_model.get_feature_importance(), dtype=float)
                imp_parts.append((cb_imp, w_cat))
            except (ImportError, OSError):
                pass

        if (
            fam
            in {
                "ridge",
                "lgbm_ridge_ensemble",
                "xgb_ridge_ensemble",
                "catboost_ridge_ensemble",
                "lgbm_xgb_cat_ridge",
            }
            or not fitted
        ):
            w_ridge = (
                1.0
                if fam == "ridge"
                else (0.20 if fam == "lgbm_xgb_cat_ridge" else 0.45)
            )
            ridge_model = Ridge(alpha=60.0, random_state=self.config.seed)
            ridge_model.fit(x_np, y_np, sample_weight=sample_weight)
            fitted.append(("ridge", ridge_model, w_ridge))
            imp_parts.append((np.abs(ridge_model.coef_), w_ridge))

        imp = np.zeros(x_np.shape[1], dtype=float)
        w_sum = 0.0
        for part_imp, w_m in imp_parts:
            s_val = float(np.sum(part_imp))
            if s_val > 0.0:
                imp += w_m * (part_imp / s_val)
                w_sum += w_m
        if w_sum > 0.0:
            imp /= w_sum
        return fitted, imp

    def _predict_scores(
        self,
        models: list[tuple[str, Any, float]],
        x_test: pd.DataFrame,
    ) -> pd.Series:
        x_np = np.nan_to_num(x_test.to_numpy(dtype=float), nan=0.0)
        weighted_parts: list[tuple[pd.Series, float]] = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _name, mdl, weight in models:
                if mdl is not None and weight > 0.0:
                    weighted_parts.append(
                        (pd.Series(mdl.predict(x_np), index=x_test.index), float(weight))
                    )

        if len(weighted_parts) == 1:
            combined = weighted_parts[0][0]
        else:
            def _cs_z(s: pd.Series) -> pd.Series:
                grp = s.groupby(level="datetime")
                return (s - grp.transform("mean")) / (grp.transform("std").fillna(0.0) + 1e-8)

            total_w = sum(w for _, w in weighted_parts)
            combined = sum(
                (_cs_z(s) * (w / total_w) for s, w in weighted_parts),
                start=pd.Series(0.0, index=x_test.index),
            )
        return combined.rename("score")


def _compute_regime_exposure(
    *,
    config: PortfolioOptimizationConfig,
    bench_closes: pd.Series,
    universe_above_ma20_ratio: float,
    signal_day: pd.Timestamp,
    current_drawdown: float,
) -> Decimal:
    """Compute causal target gross equity exposure using only signal_day or earlier data."""
    base = float(config.base_target_exposure)
    hist = bench_closes.loc[:signal_day].dropna()
    if config.regime_mode == "none" or len(hist) < 60:
        exposure = base
    elif config.regime_mode == "binary_ma60_p3":
        ma60 = float(hist.tail(60).mean())
        exposure = 0.50 if float(hist.iloc[-1]) >= ma60 else 0.25
    elif config.regime_mode == "breadth_crash_guard":
        # Surgical systemic liquidity-crash guard: preserve 100% of normal equity participation,
        # de-risking ONLY when market-wide breadth collapses (<18%) below falling MA60.
        last_c = float(hist.iloc[-1])
        ma20 = float(hist.tail(20).mean())
        ma60 = float(hist.tail(60).mean())
        if last_c < ma60 and last_c < ma20 and universe_above_ma20_ratio < 0.16:
            exposure = base * 0.35
        elif last_c < ma60 and last_c < ma20 and universe_above_ma20_ratio < 0.24:
            exposure = base * 0.62
        else:
            exposure = base
    else:
        last_c = float(hist.iloc[-1])
        ma20 = float(hist.tail(20).mean())
        ma60 = float(hist.tail(60).mean())
        ret20 = hist.pct_change().dropna().tail(20)
        # Use A-share downside semi-volatility (times sqrt(2) to match normal vol scale)
        # so high-velocity upside policy breakouts are NEVER penalized!
        if len(ret20) >= 10:
            neg_r = np.minimum(ret20.to_numpy(dtype=float), 0.0)
            downside_ann_vol = float(math.sqrt(np.mean(neg_r**2) * 2.0) * math.sqrt(252.0))
        else:
            downside_ann_vol = 0.16
        vol_scalar = min(1.06, max(0.60, config.target_annual_vol / max(downside_ann_vol, 0.10)))

        if last_c >= ma60:
            regime_mult = 1.02 if last_c >= ma20 else 0.92
        elif last_c >= ma20 and universe_above_ma20_ratio >= 0.45:
            # Early V-rebound recovery before MA60 turns: participate immediately!
            regime_mult = 0.88
        else:
            regime_mult = 0.48 if universe_above_ma20_ratio < 0.30 else 0.62
        exposure = min(0.94, base * regime_mult * vol_scalar)

    # Smooth pre-halt drawdown dampener
    if config.drawdown_derisk_start is not None and current_drawdown > config.drawdown_derisk_start:
        ceiling = (
            config.drawdown_halt_limit
            if config.drawdown_halt_limit is not None
            and config.drawdown_halt_limit > config.drawdown_derisk_start
            else config.drawdown_derisk_start + 0.06
        )
        progress = min(
            1.0,
            (current_drawdown - config.drawdown_derisk_start)
            / (ceiling - config.drawdown_derisk_start),
        )
        exposure *= max(0.25, 1.0 - 0.70 * progress)

    return Decimal(str(round(min(0.95, max(0.0, exposure)), 4)))


def run_portfolio_backtest(
    *,
    market_df: pd.DataFrame,
    scores: pd.Series,
    portfolio_config: PortfolioOptimizationConfig,
    signal_config: SignalEngineConfig,
    benchmark_symbol: str,
    feature_importances: dict[str, float] | None = None,
    pit_industry_df: pd.DataFrame | None = None,
) -> PortfolioBacktestReport:
    """Execute multi-asset portfolio simulation through QTrade's mandatory TradingService."""
    assert_simulation_safety()

    df = market_df.copy()
    df["datetime"] = pd.to_datetime(df["date"])
    df = df.sort_values(["datetime", "symbol"]).drop_duplicates(["datetime", "symbol"])

    raw_open_p = df.pivot(index="datetime", columns="symbol", values="raw_open").astype(float)
    raw_close_p = df.pivot(index="datetime", columns="symbol", values="raw_close").astype(float)
    hfq_close_p = df.pivot(index="datetime", columns="symbol", values="hfq_close").astype(float)
    vol_p = df.pivot(index="datetime", columns="symbol", values="volume").astype(float)

    adj_factor_p = (hfq_close_p / raw_close_p.where(raw_close_p > 0)).ffill()
    hfq_ret1_p = hfq_close_p / hfq_close_p.shift(1) - 1.0
    vol20_p = hfq_ret1_p.rolling(20, min_periods=10).std(ddof=1)
    ma20_p = hfq_close_p.rolling(20, min_periods=20).mean()
    above_ma20_ratio = (hfq_close_p >= ma20_p).mean(axis=1)

    non_bm_cols = [
        c
        for c in hfq_close_p.columns
        if c not in {benchmark_symbol, portfolio_config.defensive_etf_symbol}
    ]
    hfq_eq_only = hfq_close_p[non_bm_cols] if non_bm_cols else hfq_close_p
    ma20_eq_only = hfq_eq_only.rolling(20, min_periods=15).mean()
    wf_breadth_s = (
        (hfq_eq_only >= ma20_eq_only)
        .where(hfq_eq_only.notna() & ma20_eq_only.notna())
        .mean(axis=1)
    )
    wf_ret1_s = hfq_eq_only.pct_change(fill_method=None).mean(axis=1)
    wf_ret5_s = hfq_eq_only.pct_change(5, fill_method=None).mean(axis=1)

    if benchmark_symbol in hfq_close_p.columns:
        bench_closes = hfq_close_p[benchmark_symbol]
    else:
        bench_closes = hfq_close_p.mean(axis=1)

    sym_to_col: dict[str, int] = {str(s): i for i, s in enumerate(raw_open_p.columns)}
    pit_ind_arr: np.ndarray | None = None
    if portfolio_config.max_per_industry is not None and pit_industry_df is not None:
        from qtrade.research.external_data_enrichment import build_pit_industry_matrix

        pit_ind_arr = build_pit_industry_matrix(
            raw_open_p.index, raw_open_p.columns, pit_industry_df
        ).to_numpy(dtype=str)
    raw_open_arr = raw_open_p.to_numpy(dtype=float)
    raw_close_arr = raw_close_p.to_numpy(dtype=float)
    vol_arr = vol_p.to_numpy(dtype=float)
    adj_factor_arr = adj_factor_p.to_numpy(dtype=float)
    hfq_ret1_arr = hfq_ret1_p.to_numpy(dtype=float)
    vol20_arr = vol20_p.to_numpy(dtype=float)

    limit_up_arr = (
        df.pivot(index="datetime", columns="symbol", values="limit_up")
        .reindex(index=raw_open_p.index, columns=raw_open_p.columns)
        .to_numpy(dtype=float)
        if "limit_up" in df.columns
        else None
    )
    limit_down_arr = (
        df.pivot(index="datetime", columns="symbol", values="limit_down")
        .reindex(index=raw_open_p.index, columns=raw_open_p.columns)
        .to_numpy(dtype=float)
        if "limit_down" in df.columns
        else None
    )
    buy_elig_arr = (
        df.pivot(index="datetime", columns="symbol", values="buy_eligible")
        .reindex(index=raw_open_p.index, columns=raw_open_p.columns)
        .fillna(False)
        .to_numpy(dtype=bool)
        if "buy_eligible" in df.columns
        else None
    )
    sell_elig_arr = (
        df.pivot(index="datetime", columns="symbol", values="sell_eligible")
        .reindex(index=raw_open_p.index, columns=raw_open_p.columns)
        .fillna(False)
        .to_numpy(dtype=bool)
        if "sell_eligible" in df.columns
        else None
    )

    all_symbols = sorted(raw_open_p.columns)
    instruments: dict[str, Instrument] = {}
    for sym in all_symbols:
        exchange = "SSE" if sym.lower().startswith("sh") else "SZSE"
        instruments[sym] = Instrument(
            symbol=sym,
            exchange=exchange,
            security_type=portfolio_config.security_type,
            lot_size=portfolio_config.lot_size,
            price_tick=portfolio_config.price_tick,
            tradable=True,
        )

    audit = AuditLog()
    ledger = Ledger(portfolio_config.opening_cash, audit)
    sellability = SellabilityLedger()
    oms = OrderManager(audit)
    fees = FeeSchedule(
        version="a-share-sim-v2-wan2p5",
        commission_rate=portfolio_config.commission_rate,
        sell_tax_rate=portfolio_config.sell_tax_rate,
        transfer_rate=portfolio_config.transfer_rate,
        minimum_commission=portfolio_config.minimum_commission,
    )
    gateway = PaperGateway(oms, ledger, audit, fees)
    limits = RiskLimits(
        max_order_value=portfolio_config.opening_cash * Decimal("20"),
        max_position_quantity=100_000_000,
        max_gross_exposure=portfolio_config.opening_cash * Decimal("30"),
        max_price_deviation=Decimal("0.05"),
        market_data_max_age=timedelta(hours=24),
        cash_reserve=Decimal("0"),
        estimated_buy_fee_rate=portfolio_config.commission_rate + portfolio_config.transfer_rate,
        minimum_buy_fee=portfolio_config.minimum_commission,
    )
    risk_engine = RiskEngine(limits, audit)
    trading_service = TradingService(
        risk=risk_engine,
        oms=oms,
        gateway=gateway,
        runtime_mode=RuntimeMode.BACKTEST,
    )

    score_sessions = sorted(scores.index.get_level_values("datetime").unique())
    all_sessions = list(raw_open_p.index)
    first_signal_ts = score_sessions[0]
    start_idx = max(1, all_sessions.index(first_signal_ts) + 1)
    eval_sessions = all_sessions[start_idx:]

    entry_session_idx: dict[str, int] = {}
    high_water = float(portfolio_config.opening_cash)
    halted_by_drawdown = False
    pending_replenishment = False
    was_in_waterfall_panic = False

    equity_curve: list[dict[str, Any]] = []
    executed_trades: list[dict[str, Any]] = []
    total_fees = Decimal("0")
    total_traded_notional = Decimal("0")
    rejected_orders = 0
    order_seq = 0

    bench_start_val = float(bench_closes.loc[eval_sessions[0]])
    quantize_fn = (
        _quantize_mill if portfolio_config.price_tick == Decimal("0.001") else _quantize_cent
    )
    slip_frac = portfolio_config.slippage_bps_per_side / Decimal("10000")

    def _is_open_tradable(sym: str, idx: int, side: Side) -> tuple[bool, Decimal]:
        col_i = sym_to_col.get(sym)
        if col_i is None:
            return False, Decimal("0")
        if side is Side.BUY and buy_elig_arr is not None and not buy_elig_arr[idx, col_i]:
            return False, Decimal("0")
        if side is Side.SELL and sell_elig_arr is not None and not sell_elig_arr[idx, col_i]:
            return False, Decimal("0")
        ro = raw_open_arr[idx, col_i]
        vol = vol_arr[idx, col_i]
        if not (math.isfinite(ro) and ro > 0 and math.isfinite(vol) and vol > 0):
            return False, Decimal("0")
        open_dec = quantize_fn(Decimal(str(ro)))
        if open_dec <= 0:
            return False, Decimal("0")
        if side is Side.BUY and limit_up_arr is not None:
            lu = limit_up_arr[idx, col_i]
            if math.isfinite(lu) and lu > 0:
                if open_dec >= quantize_fn(Decimal(str(lu))):
                    return False, open_dec
                return True, open_dec
        if side is Side.SELL and limit_down_arr is not None:
            ld = limit_down_arr[idx, col_i]
            if math.isfinite(ld) and ld > 0:
                if open_dec <= quantize_fn(Decimal(str(ld))):
                    return False, open_dec
                return True, open_dec
        if portfolio_config.price_limit_fraction is not None and idx > 0:
            prev_rc = raw_close_arr[idx - 1, col_i]
            prev_f = adj_factor_arr[idx - 1, col_i]
            curr_f = adj_factor_arr[idx, col_i]
            if math.isfinite(prev_rc) and prev_rc > 0 and prev_f > 0 and curr_f > 0:
                ex_ref = prev_rc * (prev_f / curr_f)
                lim = float(portfolio_config.price_limit_fraction)
                up_lim = quantize_fn(Decimal(str(ex_ref * (1.0 + lim))))
                dn_lim = quantize_fn(Decimal(str(ex_ref * (1.0 - lim))))
                if side is Side.BUY and open_dec >= up_lim:
                    return False, open_dec
                if side is Side.SELL and open_dec <= dn_lim:
                    return False, open_dec
        return True, open_dec

    def _submit_and_fill(
        *,
        sym: str,
        side: Side,
        qty: int,
        raw_open_price: Decimal,
        exec_ts: datetime,
        exec_day: date,
        sellable_on_day: date | None,
        reason: str,
    ) -> bool:
        nonlocal order_seq, total_fees, total_traded_notional, rejected_orders
        if qty <= 0 or qty % portfolio_config.lot_size != 0:
            return False
        exec_price = (
            quantize_fn(raw_open_price * (Decimal("1") + slip_frac))
            if side is Side.BUY
            else quantize_fn(raw_open_price * (Decimal("1") - slip_frac))
        )
        if exec_price <= 0:
            return False

        order_seq += 1
        req = OrderRequest(
            idempotency_key=f"OPT-{portfolio_config.name}-{exec_day.isoformat()}-{order_seq}",
            strategy_id=portfolio_config.name,
            portfolio_id=portfolio_config.name,
            symbol=sym,
            side=side,
            price=exec_price,
            quantity=qty,
            created_at=exec_ts,
            trading_day=exec_day,
            sellable_on=sellable_on_day if side is Side.BUY else None,
        )
        market_prices = {sym: raw_open_price}
        for held_sym, pos in ledger.account.positions.items():
            if pos.quantity > 0 and held_sym not in market_prices:
                market_prices[held_sym] = pos.average_cost

        ctx = RiskContext(
            account=ledger.account,
            instruments=instruments,
            market_prices=market_prices,
            market_timestamp=exec_ts,
            gateway_connected=True,
            reconciliation_ok=True,
            now=exec_ts,
            sellable_quantities={
                sym: sellability.sellable_quantity(sym, exec_day),
            },
        )
        order, _ = trading_service.submit(req, ctx, now=exec_ts)
        if order.status not in {OrderStatus.ACCEPTED, OrderStatus.PARTIALLY_FILLED}:
            rejected_orders += 1
            return False
        trade, created = gateway.fill(
            order,
            fill_key=f"OPT-FILL-{order.internal_order_id}",
            price=exec_price,
            quantity=qty,
            now=exec_ts,
        )
        if not created:
            return False
        if side is Side.BUY:
            assert sellable_on_day is not None
            sellability.acquire(sym, qty, exec_day, sellable_on_day)
        else:
            sellability.dispose(sym, qty, exec_day)
        total_fees += trade.fee
        total_traded_notional += trade.price * trade.quantity
        executed_trades.append(
            {
                "trade_id": trade.trade_id,
                "order_id": order.internal_order_id,
                "date": exec_day.isoformat(),
                "symbol": sym,
                "side": side.value,
                "price": float(trade.price),
                "quantity": trade.quantity,
                "notional_cny": float(trade.price * trade.quantity),
                "fee_cny": float(trade.fee),
                "reason": reason,
            }
        )
        return True

    for step_num, session_ts in enumerate(eval_sessions):
        g_idx = all_sessions.index(session_ts)
        signal_ts = all_sessions[g_idx - 1]
        exec_day = session_ts.date()
        exec_dt = datetime.combine(exec_day, time(9, 30), tzinfo=SHANGHAI_TZ).astimezone(UTC)

        lag = portfolio_config.sellability_lag_days
        sellable_idx = min(g_idx + lag, len(all_sessions) - 1)
        sellable_on = (
            all_sessions[sellable_idx].date()
            if g_idx + lag < len(all_sessions)
            else exec_day + timedelta(days=max(1, lag))
        )

        # 1. Reconcile morning ex-dividend/split adjustments on held raw positions
        for sym, pos in list(ledger.account.positions.items()):
            if pos.quantity <= 0:
                continue
            col_i = sym_to_col[sym]
            prev_f = adj_factor_arr[g_idx - 1, col_i]
            curr_f = adj_factor_arr[g_idx, col_i]
            prev_rc = raw_close_arr[g_idx - 1, col_i]
            if (
                math.isfinite(prev_f)
                and math.isfinite(curr_f)
                and prev_f > 0
                and curr_f > 0
                and abs(curr_f / prev_f - 1.0) > 1e-4
                and math.isfinite(prev_rc)
                and prev_rc > 0
            ):
                # Credit implied cash/dividend difference to preserve total-return parity
                ex_ref = prev_rc * (prev_f / curr_f)
                per_share_div = Decimal(str(prev_rc - ex_ref))
                cash_delta = _quantize_cent(per_share_div * Decimal(pos.quantity))
                if ledger.account.cash + cash_delta >= Decimal("0"):
                    ledger.account.cash += cash_delta
                    audit.record(
                        AuditEvent(
                            event_type="CORPORATE_ACTION_RECONCILED",
                            service="accounting",
                            message=f"symbol={sym}; cash_delta={cash_delta}",
                            timestamp=exec_dt,
                        )
                    )

        # Prior-close confirmed NAV and drawdown before opening decisions
        prior_equity_val = Decimal("0")
        for sym, pos in ledger.account.positions.items():
            if pos.quantity > 0:
                prc = raw_close_arr[g_idx - 1, sym_to_col[sym]]
                mark = Decimal(str(prc)) if math.isfinite(prc) and prc > 0 else pos.average_cost
                prior_equity_val += mark * pos.quantity
        prior_nav = ledger.account.cash + prior_equity_val
        prior_dd = max(0.0, 1.0 - float(prior_nav) / high_water)

        if (
            portfolio_config.drawdown_halt_limit is not None
            and prior_dd >= portfolio_config.drawdown_halt_limit
        ):
            halted_by_drawdown = True

        # Fetch prior-session causal alpha scores
        try:
            day_scores = scores.xs(signal_ts, level="datetime").dropna()
        except KeyError:
            day_scores = pd.Series(dtype=float)

        def_sym = portfolio_config.defensive_etf_symbol
        if def_sym is not None and def_sym in day_scores.index:
            day_scores = day_scores.drop(index=def_sym)

        ranked_pairs = sorted(
            [
                (str(sym), float(val))
                for sym, val in day_scores.items()
                if math.isfinite(float(val))
            ],
            key=lambda item: (-item[1], item[0]),
        )
        rank_map = {sym: r_idx for r_idx, (sym, _) in enumerate(ranked_pairs)}
        score_map = dict(ranked_pairs)

        in_waterfall_panic = False
        if portfolio_config.waterfall_breadth_threshold is not None:
            wf_br = float(wf_breadth_s.get(signal_ts, 0.5))
            wf_r5 = float(wf_ret5_s.get(signal_ts, 0.0))
            wf_r1 = float(wf_ret1_s.get(signal_ts, 0.0))
            in_waterfall_panic = (
                math.isfinite(wf_br)
                and math.isfinite(wf_r5)
                and math.isfinite(wf_r1)
                and wf_br < portfolio_config.waterfall_breadth_threshold
                and wf_r5 < portfolio_config.waterfall_ret5_threshold
                and wf_r1 < -0.002
            )
        panic_just_cleared = was_in_waterfall_panic and not in_waterfall_panic
        was_in_waterfall_panic = in_waterfall_panic

        is_rebalance_day = (
            (step_num % portfolio_config.rebalance_sessions == 0) or panic_just_cleared
        )
        do_replenish_today = pending_replenishment and portfolio_config.t1_cash_replenishment
        pending_replenishment = False

        # Snapshot confirmed cash BEFORE today's sells if prior_confirmed_cash_only is set
        confirmed_cash_before_sells = ledger.account.cash

        # 2. Evaluate exits: risk halt, max-holding expiry, or rebalance rank/cost replacement
        held_equities = [
            sym
            for sym, pos in ledger.account.positions.items()
            if pos.quantity > 0 and sym != def_sym
        ]
        sells_executed_today = False

        if halted_by_drawdown:
            for sym in sorted(held_equities):
                sell_qty = sellability.sellable_quantity(sym, exec_day)
                ok, open_px = _is_open_tradable(sym, g_idx, Side.SELL)
                if (
                    sell_qty > 0
                    and ok
                    and _submit_and_fill(
                        sym=sym,
                        side=Side.SELL,
                        qty=sell_qty,
                        raw_open_price=open_px,
                        exec_ts=exec_dt,
                        exec_day=exec_day,
                        sellable_on_day=None,
                        reason="RISK_DRAWDOWN_HALT_EXIT",
                    )
                ):
                    entry_session_idx.pop(sym, None)
        elif in_waterfall_panic:
            ordered_panic = sorted(
                held_equities,
                key=lambda s: (score_map.get(s, -999.0), s),
            )
            cur_eq_panic = float(prior_equity_val)
            target_panic_val = float(prior_nav * portfolio_config.waterfall_target_exposure)
            for sym in ordered_panic:
                if cur_eq_panic <= target_panic_val:
                    break
                sell_qty = sellability.sellable_quantity(sym, exec_day)
                ok, open_px = _is_open_tradable(sym, g_idx, Side.SELL)
                if (
                    sell_qty > 0
                    and ok
                    and _submit_and_fill(
                        sym=sym,
                        side=Side.SELL,
                        qty=sell_qty,
                        raw_open_price=open_px,
                        exec_ts=exec_dt,
                        exec_day=exec_day,
                        sellable_on_day=None,
                        reason="ACUTE_WATERFALL_CAPITULATION_DERISK",
                    )
                ):
                    cur_eq_panic -= float(open_px) * sell_qty
                    if ledger.account.position_quantity(sym) == 0:
                        entry_session_idx.pop(sym, None)
        else:
            # Determine target exposure from causal signal_ts benchmark & breadth
            b_ratio = (
                float(above_ma20_ratio.loc[signal_ts])
                if signal_ts in above_ma20_ratio.index
                else 0.5
            )
            target_exposure = _compute_regime_exposure(
                config=portfolio_config,
                bench_closes=bench_closes,
                universe_above_ma20_ratio=b_ratio,
                signal_day=signal_ts,
                current_drawdown=prior_dd,
            )

            # Check max-hold expiry every session; check rank exits on rebalance days
            # Sort held equities worst-score first so max_drops_per_rebalance exits worst first
            best_new_score = max(
                (
                    sc
                    for sym, sc in ranked_pairs[: portfolio_config.topk]
                    if sym not in held_equities
                ),
                default=None,
            )
            ordered_held = sorted(
                held_equities,
                key=lambda s: (score_map.get(s, -999.0), s),
            )
            rank_drops_done = 0
            for sym in ordered_held:
                held_age = step_num - entry_session_idx.get(sym, step_num)
                sell_qty = sellability.sellable_quantity(sym, exec_day)
                if sell_qty <= 0:
                    continue
                exit_reason: str | None = None
                if held_age >= portfolio_config.max_hold_sessions:
                    exit_reason = "MAX_HOLDING_AGE_EXPIRY"
                elif (
                    is_rebalance_day
                    and held_age >= portfolio_config.min_hold_sessions
                    and ranked_pairs
                ):
                    if (
                        portfolio_config.max_drops_per_rebalance is not None
                        and rank_drops_done >= portfolio_config.max_drops_per_rebalance
                    ):
                        exit_reason = None
                    else:
                        curr_rank = rank_map.get(sym, 999_999)
                        if curr_rank >= portfolio_config.retain_topk:
                            curr_sc = score_map.get(sym, -3.0)
                            if (
                                portfolio_config.cost_gate_score_z > 0
                                and best_new_score is not None
                                and (best_new_score - curr_sc) < portfolio_config.cost_gate_score_z
                            ):
                                exit_reason = None
                            else:
                                exit_reason = "RANK_HYSTERESIS_EXIT"

                if exit_reason is not None:
                    ok, open_px = _is_open_tradable(sym, g_idx, Side.SELL)
                    if ok and _submit_and_fill(
                        sym=sym,
                        side=Side.SELL,
                        qty=sell_qty,
                        raw_open_price=open_px,
                        exec_ts=exec_dt,
                        exec_day=exec_day,
                        sellable_on_day=None,
                        reason=exit_reason,
                    ):
                        sells_executed_today = True
                        if exit_reason == "RANK_HYSTERESIS_EXIT":
                            rank_drops_done += 1
                        if ledger.account.position_quantity(sym) == 0:
                            entry_session_idx.pop(sym, None)

            # Delta-only release from defensive ETF: liquidate only target equity shortfall
            if def_sym is not None and (is_rebalance_day or do_replenish_today):
                def_qty = sellability.sellable_quantity(def_sym, exec_day)
                if def_qty > 0:
                    cur_eq_est = sum(
                        (
                            Decimal(str(raw_open_arr[g_idx, sym_to_col[s]]))
                            * ledger.account.position_quantity(s)
                        )
                        for s in held_equities
                        if math.isfinite(raw_open_arr[g_idx, sym_to_col[s]])
                    )
                    target_eq_need = max(Decimal("0"), prior_nav * target_exposure - cur_eq_est)
                    cash_now = (
                        min(confirmed_cash_before_sells, ledger.account.cash)
                        if portfolio_config.prior_confirmed_cash_only
                        else ledger.account.cash
                    )
                    shortfall = target_eq_need - cash_now
                    if shortfall > portfolio_config.min_order_notional:
                        ok_d, open_d = _is_open_tradable(def_sym, g_idx, Side.SELL)
                        if ok_d and open_d > 0:
                            needed_lots = (
                                int((shortfall / open_d).to_integral_value(rounding=ROUND_HALF_UP))
                                // portfolio_config.lot_size
                                + 1
                            ) * portfolio_config.lot_size
                            sell_def_qty = min(def_qty, needed_lots)
                            if sell_def_qty > 0 and _submit_and_fill(
                                sym=def_sym,
                                side=Side.SELL,
                                qty=sell_def_qty,
                                raw_open_price=open_d,
                                exec_ts=exec_dt,
                                exec_day=exec_day,
                                sellable_on_day=None,
                                reason="DEFENSIVE_CASH_SWEEP_DELTA_RELEASE",
                            ):
                                sells_executed_today = True

            # 3. Execute new equity entries on rebalance day or T+1 post-sell replenishment day
            if (
                (is_rebalance_day or do_replenish_today)
                and ranked_pairs
                and target_exposure > Decimal("0")
            ):
                active_equities = [
                    sym
                    for sym, pos in ledger.account.positions.items()
                    if pos.quantity > 0 and sym != def_sym
                ]
                open_slots = max(0, portfolio_config.topk - len(active_equities))
                spendable_cash = (
                    min(confirmed_cash_before_sells, ledger.account.cash)
                    if portfolio_config.prior_confirmed_cash_only
                    else ledger.account.cash
                )

                current_eq_val = Decimal("0")
                for sym in active_equities:
                    qty = ledger.account.position_quantity(sym)
                    ro = raw_open_arr[g_idx, sym_to_col[sym]]
                    px = (
                        Decimal(str(ro))
                        if math.isfinite(ro) and ro > 0
                        else ledger.account.positions[sym].average_cost
                    )
                    current_eq_val += px * qty

                target_eq_budget = prior_nav * target_exposure
                strict_eq_room = max(Decimal("0"), target_eq_budget - current_eq_val)
                if (
                    portfolio_config.regime_mode == "none"
                    and portfolio_config.drawdown_derisk_start is None
                ):
                    per_slot_room = (
                        target_eq_budget / Decimal(portfolio_config.topk)
                    ) * Decimal(open_slots)
                    remaining_eq_room = max(strict_eq_room, per_slot_room)
                else:
                    remaining_eq_room = strict_eq_room
                buy_pool_cash = min(spendable_cash, remaining_eq_room)

                max_single_budget = prior_nav * max(
                    portfolio_config.max_single_weight,
                    target_exposure / Decimal(portfolio_config.topk) * Decimal("1.35"),
                )
                slot_affordability_cap = min(
                    buy_pool_cash,
                    max(max_single_budget, buy_pool_cash / Decimal(max(1, open_slots))),
                )

                if open_slots > 0 and buy_pool_cash >= portfolio_config.min_order_notional:
                    ind_counts: dict[str, int] = {}
                    if (
                        portfolio_config.max_per_industry is not None
                        and pit_ind_arr is not None
                    ):
                        for h_sym in active_equities:
                            ind_c = str(pit_ind_arr[g_idx - 1, sym_to_col[h_sym]])
                            if ind_c != "UNASSIGNED":
                                ind_counts[ind_c] = ind_counts.get(ind_c, 0) + 1

                    candidates: list[tuple[str, float, float, Decimal]] = []
                    for r_pos, (sym, sc) in enumerate(ranked_pairs):
                        # On T+1 replenishment days, only buy top-K leaders, never leftovers
                        if (
                            do_replenish_today
                            and not is_rebalance_day
                            and r_pos >= portfolio_config.topk
                        ):
                            break
                        if sym in active_equities:
                            continue
                        if (
                            portfolio_config.max_per_industry is not None
                            and pit_ind_arr is not None
                        ):
                            c_ind = str(pit_ind_arr[g_idx - 1, sym_to_col[sym]])
                            if (
                                c_ind != "UNASSIGNED"
                                and ind_counts.get(c_ind, 0) >= portfolio_config.max_per_industry
                            ):
                                continue
                        if portfolio_config.anti_chase_daily_return is not None:
                            r1 = hfq_ret1_arr[g_idx - 1, sym_to_col[sym]]
                            if math.isfinite(r1) and r1 >= portfolio_config.anti_chase_daily_return:
                                continue
                        ok, open_px = _is_open_tradable(sym, g_idx, Side.BUY)
                        if not ok:
                            continue
                        exec_lot_cost = (
                            quantize_fn(open_px * (Decimal("1") + slip_frac))
                            * portfolio_config.lot_size
                            + portfolio_config.minimum_commission
                        )
                        # Ensure at least 1 whole 100-share lot is affordable within a single slot!
                        if exec_lot_cost > slot_affordability_cap:
                            continue
                        v20 = vol20_arr[g_idx - 1, sym_to_col[sym]]
                        sigma = float(v20) if math.isfinite(v20) and v20 > 0.005 else 0.025
                        candidates.append((sym, sc, sigma, open_px))
                        if (
                            portfolio_config.max_per_industry is not None
                            and pit_ind_arr is not None
                        ):
                            c_ind = str(pit_ind_arr[g_idx - 1, sym_to_col[sym]])
                            if c_ind != "UNASSIGNED":
                                ind_counts[c_ind] = ind_counts.get(c_ind, 0) + 1
                        if len(candidates) >= open_slots:
                            break

                    if candidates:
                        if portfolio_config.position_sizing == "inv_vol_conviction":
                            raw_w = [
                                (1.0 / c[2]) * (1.0 + 0.25 * max(-1.5, min(2.5, c[1])))
                                for c in candidates
                            ]
                            w_sum = sum(raw_w) or 1.0
                            weights = [Decimal(str(w / w_sum)) for w in raw_w]
                        else:
                            eq_w = Decimal("1") / Decimal(len(candidates))
                            weights = [eq_w for _ in candidates]

                        for idx_c, ((sym, _, _, open_px), w) in enumerate(
                            zip(candidates, weights, strict=True)
                        ):
                            avail = (
                                min(confirmed_cash_before_sells, ledger.account.cash)
                                if portfolio_config.prior_confirmed_cash_only
                                else ledger.account.cash
                            )
                            slots_left = max(1, len(candidates) - idx_c)
                            equal_fallback = avail / Decimal(slots_left)
                            alloc = min(
                                avail,
                                max(buy_pool_cash * w, min(equal_fallback, max_single_budget)),
                                max_single_budget,
                            )
                            exec_buy_px = quantize_fn(open_px * (Decimal("1") + slip_frac))
                            est_fee = max(
                                alloc * portfolio_config.commission_rate,
                                portfolio_config.minimum_commission,
                            )
                            if alloc <= est_fee + portfolio_config.min_order_notional:
                                continue
                            raw_shares = int(
                                (
                                    (alloc - est_fee * Decimal("1.1")) / exec_buy_px
                                ).to_integral_value(rounding=ROUND_DOWN)
                            )
                            lot_qty = (
                                raw_shares // portfolio_config.lot_size
                            ) * portfolio_config.lot_size
                            if lot_qty <= 0:
                                continue
                            notional = exec_buy_px * lot_qty
                            if notional < portfolio_config.min_order_notional:
                                continue
                            # Round-trip fee-floor cost gate check
                            rt_fee = fees.calculate(
                                Side.BUY, exec_buy_px, lot_qty
                            ) + fees.calculate(Side.SELL, exec_buy_px, lot_qty)
                            if rt_fee / notional > portfolio_config.cost_gate_roundtrip_Cap:
                                continue
                            if _submit_and_fill(
                                sym=sym,
                                side=Side.BUY,
                                qty=lot_qty,
                                raw_open_price=open_px,
                                exec_ts=exec_dt,
                                exec_day=exec_day,
                                sellable_on_day=sellable_on,
                                reason="REPLENISH_BUY" if do_replenish_today else "REBALANCE_BUY",
                            ):
                                entry_session_idx.setdefault(sym, step_num)
                                if portfolio_config.prior_confirmed_cash_only:
                                    confirmed_cash_before_sells = min(
                                        confirmed_cash_before_sells, ledger.account.cash
                                    )

                # If sells happened today and slots remain open because prior_confirmed_cash_only
                # blocked spending today's unconfirmed sell proceeds, schedule T+1 replenishment!
                now_held = sum(
                    1
                    for sym, pos in ledger.account.positions.items()
                    if pos.quantity > 0 and sym != def_sym
                )
                if (
                    sells_executed_today
                    and portfolio_config.t1_cash_replenishment
                    and now_held < portfolio_config.topk
                ):
                    pending_replenishment = True

            # Delta-only defensive ETF sweep: only sweep large risk-off cash (>25% NAV)
            if (
                def_sym is not None
                and def_sym in instruments
                and is_rebalance_day
                and not pending_replenishment
                and target_exposure < Decimal("0.65")
            ):
                idle_cash = (
                    min(confirmed_cash_before_sells, ledger.account.cash)
                    if portfolio_config.prior_confirmed_cash_only
                    else ledger.account.cash
                )
                reserve_floor = prior_nav * Decimal("0.15")
                sweep_budget = idle_cash - reserve_floor
                if sweep_budget >= max(Decimal("15000"), prior_nav * Decimal("0.20")):
                    ok_d, open_d = _is_open_tradable(def_sym, g_idx, Side.BUY)
                    if ok_d:
                        exec_d = quantize_fn(open_d * (Decimal("1") + slip_frac))
                        fee_d = max(
                            sweep_budget * portfolio_config.commission_rate,
                            portfolio_config.minimum_commission,
                        )
                        lots_d = (
                            int((sweep_budget - fee_d * Decimal("1.1")) / exec_d)
                            // portfolio_config.lot_size
                        ) * portfolio_config.lot_size
                        if lots_d > 0:
                            _submit_and_fill(
                                sym=def_sym,
                                side=Side.BUY,
                                qty=lots_d,
                                raw_open_price=open_d,
                                exec_ts=exec_dt,
                                exec_day=exec_day,
                                sellable_on_day=exec_day
                                if portfolio_config.sellability_lag_days == 0
                                else sellable_on,
                                reason="DEFENSIVE_CASH_SWEEP_BUY",
                            )

        # 4. End-of-day mark-to-market valuation
        eod_eq_val = Decimal("0")
        eod_def_val = Decimal("0")
        for sym, pos in ledger.account.positions.items():
            if pos.quantity <= 0:
                continue
            rc = raw_close_arr[g_idx, sym_to_col[sym]]
            mark = Decimal(str(rc)) if math.isfinite(rc) and rc > 0 else pos.average_cost
            if sym == def_sym:
                eod_def_val += mark * pos.quantity
            else:
                eod_eq_val += mark * pos.quantity

        eod_nav = ledger.account.cash + eod_eq_val + eod_def_val
        nav_f = float(eod_nav)
        high_water = max(high_water, nav_f)
        dd_f = max(0.0, 1.0 - nav_f / high_water)
        b_close = float(bench_closes.loc[session_ts])
        bench_nav = float(portfolio_config.opening_cash) * (b_close / bench_start_val)

        equity_curve.append(
            {
                "date": exec_day.isoformat(),
                "nav_cny": round(nav_f, 2),
                "cash_cny": round(float(ledger.account.cash), 2),
                "equity_value_cny": round(float(eod_eq_val), 2),
                "defensive_value_cny": round(float(eod_def_val), 2),
                "benchmark_nav_cny": round(bench_nav, 2),
                "equity_exposure": round(float(eod_eq_val) / max(nav_f, 1e-6), 4),
                "drawdown": round(dd_f, 6),
                "holdings_count": sum(
                    1
                    for sym, pos in ledger.account.positions.items()
                    if pos.quantity > 0 and sym != def_sym
                ),
            }
        )

    metrics = _compute_performance_metrics(
        equity_curve=equity_curve,
        opening_cash=float(portfolio_config.opening_cash),
        total_fees=float(total_fees),
        total_traded_notional=float(total_traded_notional),
        trade_count=len(executed_trades),
        rejected_order_count=rejected_orders,
    )
    sig_dict = asdict(signal_config)
    port_dict = {
        k: str(v) if isinstance(v, Decimal) else v for k, v in asdict(portfolio_config).items()
    }
    digest_payload = {
        "schema_version": SCHEMA_VERSION,
        "strategy_name": portfolio_config.name,
        "signal_config": sig_dict,
        "portfolio_config": port_dict,
        "metrics": asdict(metrics),
        "first_session": equity_curve[0]["date"] if equity_curve else None,
        "last_session": equity_curve[-1]["date"] if equity_curve else None,
    }
    last_g_idx = all_sessions.index(eval_sessions[-1]) if eval_sessions else 0
    last_step = len(eval_sessions) - 1
    final_positions: list[dict[str, Any]] = []
    for sym, pos in sorted(ledger.account.positions.items()):
        if pos.quantity <= 0:
            continue
        rc = raw_close_arr[last_g_idx, sym_to_col[sym]]
        px_f = float(rc) if math.isfinite(rc) and rc > 0 else float(pos.average_cost)
        mv_f = round(px_f * pos.quantity, 2)
        held_days = max(1, last_step - entry_session_idx.get(sym, last_step) + 1)
        final_positions.append(
            {
                "symbol": sym,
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
        "next_is_scheduled_review": ((last_step + 1) % portfolio_config.rebalance_sessions == 0),
        "pending_replenishment": bool(pending_replenishment),
        "was_in_waterfall_panic": bool(was_in_waterfall_panic),
        "positions": final_positions,
    }

    return PortfolioBacktestReport(
        schema_version=SCHEMA_VERSION,
        report_id=_canonical_digest(digest_payload),
        strategy_name=portfolio_config.name,
        signal_config=sig_dict,
        portfolio_config=port_dict,
        metrics=metrics,
        equity_curve=equity_curve,
        trades=executed_trades,
        feature_importances=feature_importances or {},
        final_account_state=final_state,
    )


def _compute_performance_metrics(
    *,
    equity_curve: list[dict[str, Any]],
    opening_cash: float,
    total_fees: float,
    total_traded_notional: float,
    trade_count: int,
    rejected_order_count: int,
) -> PortfolioBacktestMetrics:
    n_days = len(equity_curve)
    if n_days == 0:
        raise ValueError("empty equity curve")

    navs = np.array([opening_cash, *[row["nav_cny"] for row in equity_curve]], dtype=float)
    benches = np.array(
        [opening_cash, *[row["benchmark_nav_cny"] for row in equity_curve]],
        dtype=float,
    )
    daily_rets = navs[1:] / navs[:-1] - 1.0

    total_ret = navs[-1] / opening_cash - 1.0
    bench_ret = benches[-1] / opening_cash - 1.0
    years = max(n_days / 252.0, 1.0 / 252.0)
    cagr = (navs[-1] / opening_cash) ** (1.0 / years) - 1.0 if navs[-1] > 0 else -1.0

    ann_vol = float(np.std(daily_rets, ddof=1) * math.sqrt(252.0)) if n_days > 1 else 0.0
    rf_daily = 0.018 / 252.0
    excess_daily = daily_rets - rf_daily
    sharpe = (
        float(np.mean(excess_daily) / np.std(daily_rets, ddof=1) * math.sqrt(252.0))
        if ann_vol > 1e-8
        else 0.0
    )
    downside = np.minimum(excess_daily, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)) * math.sqrt(252.0))
    sortino = float(np.mean(excess_daily) * 252.0 / downside_dev) if downside_dev > 1e-8 else 0.0

    max_dd = float(max(row["drawdown"] for row in equity_curve))
    calmar = float(cagr / max_dd) if max_dd > 1e-6 else 0.0
    active_days = daily_rets[np.abs(daily_rets) > 1e-9]
    win_rate = float(np.mean(active_days > 0.0)) if len(active_days) > 0 else 0.0
    avg_nav = float(np.mean(navs[1:]))
    turnover_ann = float((total_traded_notional / 2.0) / max(avg_nav, 1.0) / years)
    avg_exp = float(np.mean([row["equity_exposure"] for row in equity_curve]))

    return PortfolioBacktestMetrics(
        total_return_net=round(float(total_ret), 6),
        cagr_net=round(float(cagr), 6),
        benchmark_return=round(float(bench_ret), 6),
        excess_return_net=round(float(total_ret - bench_ret), 6),
        annualized_volatility=round(ann_vol, 6),
        sharpe_ratio=round(sharpe, 4),
        sortino_ratio=round(sortino, 4),
        calmar_ratio=round(calmar, 4),
        max_drawdown=round(max_dd, 6),
        win_rate_daily=round(win_rate, 4),
        turnover_annualized=round(turnover_ann, 4),
        total_fees_cny=round(total_fees, 2),
        fee_drag_pct_of_initial=round(total_fees / opening_cash, 6),
        avg_equity_exposure=round(avg_exp, 4),
        trade_count=trade_count,
        rejected_order_count=rejected_order_count,
        sessions_evaluated=n_days,
    )


def freeze_next_open_plan(
    *,
    market_df: pd.DataFrame,
    scores: pd.Series,
    portfolio_config: PortfolioOptimizationConfig,
    current_holdings: dict[str, dict[str, int]],
    confirmed_cash_cny: Decimal,
    is_review_session: bool = True,
    pit_industry_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Freeze T+1 morning open execution plan from T post-close data and scores.

    ``current_holdings`` maps ``symbol -> {"quantity": int, "held_sessions": int}``.
    Matches QTrade's 'formulate after T close, execute at T+1 open' rule.
    """
    assert_simulation_safety()
    latest_ts = scores.index.get_level_values("datetime").max()
    signal_date = pd.Timestamp(latest_ts).strftime("%Y-%m-%d")
    day_scores = scores.xs(latest_ts, level="datetime").dropna()

    latest_bars = market_df[pd.to_datetime(market_df["date"]) == pd.Timestamp(latest_ts)].set_index(
        "symbol"
    )
    ranked = sorted(
        [(str(sym), float(val)) for sym, val in day_scores.items() if math.isfinite(float(val))],
        key=lambda item: (-item[1], item[0]),
    )
    rank_map = {sym: idx + 1 for idx, (sym, _) in enumerate(ranked)}
    score_map = dict(ranked)

    ind_map: dict[str, str] = {}
    if pit_industry_df is not None and not pit_industry_df.empty:
        from qtrade.research.external_data_enrichment import build_pit_industry_matrix

        pit_row = build_pit_industry_matrix(
            pd.DatetimeIndex([pd.Timestamp(latest_ts)]),
            pd.Index(sorted({s for s, _ in ranked} | set(current_holdings))),
            pit_industry_df,
        ).iloc[0]
        ind_map = {str(k): str(v) for k, v in pit_row.items()}

    # Value current holdings at signal_date raw_close
    held_val = Decimal("0")
    for sym, info in current_holdings.items():
        qty = int(info.get("quantity", 0))
        if qty > 0 and sym in latest_bars.index:
            px = Decimal(str(round(float(latest_bars.loc[sym, "raw_close"]), 3)))
            held_val += px * qty
    est_nav = confirmed_cash_cny + held_val

    waterfall_panic_active = False
    if (
        portfolio_config.waterfall_breadth_threshold is not None
        and "hfq_close" in market_df.columns
    ):
        sub_m = market_df[pd.to_datetime(market_df["date"]) <= pd.Timestamp(latest_ts)].copy()
        sub_m["datetime"] = pd.to_datetime(sub_m["date"])
        sub_m = sub_m.sort_values(["datetime", "symbol"]).drop_duplicates(["datetime", "symbol"])
        hc_p = sub_m.pivot(index="datetime", columns="symbol", values="hfq_close").astype(float)
        eq_c = [
            c
            for c in hc_p.columns
            if c not in {"sh510300", portfolio_config.defensive_etf_symbol}
        ]
        hc_eq = hc_p[eq_c] if eq_c else hc_p
        if len(hc_eq) >= 20:
            m20_eq = hc_eq.rolling(20, min_periods=15).mean()
            br_last = float(
                (hc_eq.iloc[-1] >= m20_eq.iloc[-1])
                .where(hc_eq.iloc[-1].notna() & m20_eq.iloc[-1].notna())
                .mean()
            )
            r1_last = float((hc_eq.iloc[-1] / hc_eq.iloc[-2] - 1.0).mean())
            r5_last = float((hc_eq.iloc[-1] / hc_eq.iloc[-6] - 1.0).mean())
            waterfall_panic_active = (
                math.isfinite(br_last)
                and math.isfinite(r5_last)
                and math.isfinite(r1_last)
                and br_last < portfolio_config.waterfall_breadth_threshold
                and r5_last < portfolio_config.waterfall_ret5_threshold
                and r1_last < -0.002
            )

    planned_sells: list[dict[str, Any]] = []
    retained: list[dict[str, Any]] = []
    held_syms = [s for s, info in current_holdings.items() if int(info.get("quantity", 0)) > 0]
    ordered_held = sorted(held_syms, key=lambda s: (score_map.get(s, -999.0), s))
    drops = 0
    cur_panic_val = float(held_val)
    panic_floor_val = float(est_nav * portfolio_config.waterfall_target_exposure)

    for sym in ordered_held:
        qty = int(current_holdings[sym]["quantity"])
        age = int(current_holdings[sym].get("held_sessions", 0))
        rk = rank_map.get(sym, 9999)
        ref_close = (
            round(float(latest_bars.loc[sym, "raw_close"]), 3) if sym in latest_bars.index else None
        )
        should_drop = False
        reason = "RETAIN"
        if waterfall_panic_active and cur_panic_val > panic_floor_val:
            should_drop = True
            reason = "ACUTE_WATERFALL_CAPITULATION_DERISK"
            if ref_close is not None:
                cur_panic_val -= ref_close * qty
        elif age >= portfolio_config.max_hold_sessions:
            should_drop = True
            reason = "MAX_HOLDING_AGE_EXPIRY"
        elif (
            not waterfall_panic_active
            and is_review_session
            and age >= portfolio_config.min_hold_sessions
            and rk > portfolio_config.retain_topk
            and (
                portfolio_config.max_drops_per_rebalance is None
                or drops < portfolio_config.max_drops_per_rebalance
            )
        ):
            should_drop = True
            reason = "TOP20_N_DROP_ROTATION"
            drops += 1

        if should_drop:
            dn_lim = (
                round(
                    ref_close
                    * (1.0 - float(portfolio_config.price_limit_fraction or Decimal("0.10"))),
                    2,
                )
                if ref_close is not None
                else None
            )
            planned_sells.append(
                {
                    "symbol": sym,
                    "side": "SELL",
                    "quantity": qty,
                    "reference_close": ref_close,
                    "limit_down_guard": dn_lim,
                    "score_rank": rk,
                    "reason": reason,
                }
            )
        else:
            retained.append(
                {
                    "symbol": sym,
                    "quantity": qty,
                    "held_sessions": age,
                    "score_rank": rk,
                    "reference_close": ref_close,
                }
            )

    open_slots = max(0, portfolio_config.topk - len(retained))
    target_budget = est_nav * portfolio_config.base_target_exposure
    per_slot_target = target_budget / Decimal(portfolio_config.topk)
    remaining_confirmed_cash = confirmed_cash_cny
    planned_buys: list[dict[str, Any]] = []

    if is_review_session and not waterfall_panic_active and open_slots > 0:
        retained_set = {r["symbol"] for r in retained} | {s["symbol"] for s in planned_sells}
        ind_counts: dict[str, int] = {}
        if portfolio_config.max_per_industry is not None and ind_map:
            for r_item in retained:
                ic = ind_map.get(str(r_item["symbol"]), "UNASSIGNED")
                if ic != "UNASSIGNED":
                    ind_counts[ic] = ind_counts.get(ic, 0) + 1
        for sym, sc in ranked:
            if sym in retained_set or sym not in latest_bars.index:
                continue
            c_ind = ind_map.get(sym, "UNASSIGNED")
            if (
                portfolio_config.max_per_industry is not None
                and c_ind != "UNASSIGNED"
                and ind_counts.get(c_ind, 0) >= portfolio_config.max_per_industry
            ):
                continue
            bar_row = latest_bars.loc[sym]
            if "buy_eligible" in latest_bars.columns and not bool(bar_row["buy_eligible"]):
                continue
            if "is_st" in latest_bars.columns and bool(bar_row["is_st"]):
                continue
            if "suspended" in latest_bars.columns and bool(bar_row["suspended"]):
                continue
            ref_close_f = float(bar_row["raw_close"])
            if not (math.isfinite(ref_close_f) and ref_close_f > 0):
                continue
            ref_dec = Decimal(str(round(ref_close_f, 3)))
            lot_cost = ref_dec * portfolio_config.lot_size + portfolio_config.minimum_commission
            if lot_cost > per_slot_target * Decimal("1.35"):
                continue
            raw_q = int((per_slot_target * Decimal("0.985")) / ref_dec)
            lot_q = (raw_q // portfolio_config.lot_size) * portfolio_config.lot_size
            if lot_q <= 0:
                continue
            est_notional = ref_dec * lot_q
            est_fee = max(
                est_notional * portfolio_config.commission_rate,
                portfolio_config.minimum_commission,
            )
            if est_notional + est_fee <= remaining_confirmed_cash:
                funding = "CONFIRMED_PRIOR_CASH_T1_OPEN"
                remaining_confirmed_cash -= est_notional + est_fee
            else:
                funding = "DEFERRED_UNTIL_SELL_PROCEEDS_SETTLE"
            up_lim = round(
                ref_close_f
                * (1.0 + float(portfolio_config.price_limit_fraction or Decimal("0.10"))),
                2,
            )
            planned_buys.append(
                {
                    "symbol": sym,
                    "side": "BUY",
                    "planned_quantity": lot_q,
                    "reference_close": round(ref_close_f, 3),
                    "limit_up_guard": up_lim,
                    "estimated_notional_cny": round(float(est_notional), 2),
                    "score": round(sc, 4),
                    "score_rank": rank_map[sym],
                    "shenwan_l1_code": c_ind if c_ind != "UNASSIGNED" else None,
                    "funding_source": funding,
                }
            )
            if c_ind != "UNASSIGNED":
                ind_counts[c_ind] = ind_counts.get(c_ind, 0) + 1
            if len(planned_buys) >= open_slots:
                break

    plan_doc = {
        "schema_version": "qtrade.next-open-frozen-plan.v1",
        "strategy_name": portfolio_config.name,
        "signal_session": signal_date,
        "frozen_at": datetime.now(UTC).isoformat(),
        "execution_rule": "NEXT_TRADING_SESSION_OPEN_PRICE",
        "is_review_session": is_review_session,
        "topk": portfolio_config.topk,
        "max_drops_per_rebalance": portfolio_config.max_drops_per_rebalance,
        "estimated_nav_cny": round(float(est_nav), 2),
        "confirmed_cash_cny": round(float(confirmed_cash_cny), 2),
        "planned_sells": planned_sells,
        "planned_buys": planned_buys,
        "retained_holdings_count": len(retained),
        "retained_holdings": retained,
        "top10_leaderboard": [
            {"rank": i + 1, "symbol": s, "score": round(v, 4)}
            for i, (s, v) in enumerate(ranked[:10])
        ],
        "live_trading_enabled": False,
        "external_order_transmission": False,
    }
    plan_doc["plan_sha256"] = _canonical_digest(plan_doc)
    return plan_doc
