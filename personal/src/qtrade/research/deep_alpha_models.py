"""PyTorch GPU Deep Learning Cross-Sectional Alpha Engine for A-Share Quant.

Implements three genuinely distinct institutional neural architectures trained with
strictly purged expanding walk-forward splits (`exit_datetime < test_start`), daily
cross-sectional batching (`1 batch = 1 full trading day`), and combined Cross-Sectional
Pearson-IC + Top-K ListNet + Huber dual-horizon loss (`5d` 60% + `15d` 40%):

1. `ALSTMMasterNet` (`nn_alstm_master`):
   Feature-gated 2-layer GRU + Temporal Soft-Attention + O(N*K) Cross-Stock Market
   Prototype Attention (inspired by Microsoft Qlib ALSTM & MASTER).
2. `MultiScaleTCNTransformerNet` (`nn_tcn_transformer`):
   Multi-scale dilated causal 1D-CNN + 2-layer Pre-LN Temporal Transformer Encoder +
   Cross-Sectional Gated Residual interaction.
3. `Intraday5mWaveformFusionNet` (`nn_intraday5m_cnn`):
   End-to-end 1D-CNN + Squeeze-Excitation encoder operating directly on 5-day x 48-bar
   (= 240 bars) raw 5-minute intraday waveforms fused with daily context via a gated
   residual branch (gracefully handles post-archive sessions via valid waveform mask).

Safety: enforces `LIVE_TRADING_ENABLED=false` via `assert_simulation_safety()`.
"""

from __future__ import annotations

import gc
import json
import math
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from qtrade.research.strategy_optimization import (
    ALPHA36_FACTORS,
    assert_simulation_safety,
    compute_factor_panel,
    compute_forward_labels,
    preprocess_cross_section,
)
from qtrade.research.walk_forward import WalkForwardConfig, build_walk_forward_splits


@dataclass(frozen=True, slots=True)
class DeepAlphaConfig:
    arch: Literal["nn_alstm_master", "nn_tcn_transformer", "nn_intraday5m_cnn"] = "nn_alstm_master"
    feature_set: Literal[
        "alpha36_enriched",
        "alpha48_nextgen",
        "alpha_v5_hf_fund",
        "alpha_v6_compact_smart",
        "alpha_v8_deep_elite",
    ] = "alpha_v8_deep_elite"
    seq_len: int = 20
    intraday_days: int = 5
    hidden_dim: int = 128
    dropout: float = 0.25
    learning_rate: float = 1.5e-3
    weight_decay: float = 1.0e-2
    max_epochs: int = 18
    patience: int = 4
    grad_accum_days: int = 4
    val_every_epochs: int = 2
    seeds: tuple[int, ...] = (2026, 2027)
    label_horizon_sessions: int = 5
    secondary_horizon_sessions: int = 15
    secondary_horizon_weight: float = 0.40
    recency_halflife_sessions: float = 500.0
    train_sessions: int = 360
    validation_sessions: int = 80
    step_sessions: int = 60
    listnet_weight: float = 0.25
    huber_weight: float = 0.10
    listnet_temp: float = 0.50


@dataclass
class DailySequenceDataset:
    """Compact dense `(T, S, F)` daily tensor store for zero-copy day-batch slicing."""

    dates: list[pd.Timestamp]
    symbols: list[str]
    feature_names: list[str]
    features: np.ndarray  # (T, S, F) float32
    valid_feat: np.ndarray  # (T, S) bool
    train_eligible: np.ndarray  # (T, S) bool
    label_5d: np.ndarray  # (T, S) float32 (NaN if missing)
    label_15d: np.ndarray  # (T, S) float32 (NaN if missing)
    exit_idx_5d: np.ndarray  # (T, S) int32 (-1 if missing)
    exit_idx_15d: np.ndarray  # (T, S) int32 (-1 if missing)
    waveforms_5m: np.ndarray | None = None  # (T, S, 48, 6) float16
    waveform_valid: np.ndarray | None = None  # (T, S) bool


def save_sequence_dataset(ds: DailySequenceDataset, path: Path) -> None:
    """Persist built DailySequenceDataset to fast local `.npz` for multi-worker GPU sharing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        dates=np.array([ts.strftime("%Y-%m-%d") for ts in ds.dates]),
        symbols=np.array(ds.symbols),
        feature_names=np.array(ds.feature_names),
        features=ds.features,
        valid_feat=ds.valid_feat,
        train_eligible=ds.train_eligible,
        label_5d=ds.label_5d,
        label_15d=ds.label_15d,
        exit_idx_5d=ds.exit_idx_5d,
        exit_idx_15d=ds.exit_idx_15d,
    )
    tmp.replace(path)


def load_sequence_dataset(path: Path) -> DailySequenceDataset:
    """Load prebuilt DailySequenceDataset from local `.npz` in <0.5s."""
    z = np.load(path, allow_pickle=False)
    return DailySequenceDataset(
        dates=[pd.Timestamp(str(d)) for d in z["dates"].tolist()],
        symbols=[str(s) for s in z["symbols"].tolist()],
        feature_names=[str(f) for f in z["feature_names"].tolist()],
        features=z["features"],
        valid_feat=z["valid_feat"],
        train_eligible=z["train_eligible"],
        label_5d=z["label_5d"],
        label_15d=z["label_15d"],
        exit_idx_5d=z["exit_idx_5d"],
        exit_idx_15d=z["exit_idx_15d"],
    )


def build_causal_daily_sequence_dataset(
    market_df: pd.DataFrame,
    *,
    benchmark_symbol: str = "sh510300",
    tradable_symbols: list[str],
    feature_set: Literal[
        "alpha36_enriched",
        "alpha48_nextgen",
        "alpha_v5_hf_fund",
        "alpha_v6_compact_smart",
        "alpha_v8_deep_elite",
    ] = "alpha_v8_deep_elite",
    external_context: dict[str, Any] | None = None,
    label_horizon: int = 5,
    secondary_horizon: int = 15,
) -> DailySequenceDataset:
    """Build strictly causal `(T, S, F)` feature + purged label arrays for GPU training."""
    assert_simulation_safety()
    raw_factors = compute_factor_panel(
        market_df,
        benchmark_symbol=benchmark_symbol,
        feature_set=feature_set,
        external_context=external_context,
    )
    allowed = set(tradable_symbols)
    raw_factors = raw_factors.loc[raw_factors.index.get_level_values("symbol").isin(allowed)]

    core_cols = (
        list(ALPHA36_FACTORS)
        if feature_set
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
    if external_context is not None:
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

    features = preprocess_cross_section(
        raw_factors,
        winsorize_mad=3.0,
        neutralize=True,
        industry_series=ind_series,
    )
    del raw_factors, ind_series
    gc.collect()

    labels_5d = compute_forward_labels(
        market_df, horizon_sessions=label_horizon, mode="open_to_open_vol_adjusted"
    )
    labels_15d = compute_forward_labels(
        market_df, horizon_sessions=secondary_horizon, mode="open_to_open_vol_adjusted"
    )

    all_dates = sorted(features.index.get_level_values("datetime").unique())
    all_syms = sorted(s for s in features.index.get_level_values("symbol").unique() if s in allowed)
    date_to_idx = {ts: i for i, ts in enumerate(all_dates)}
    sym_to_idx = {s: j for j, s in enumerate(all_syms)}
    t_len, s_len, f_len = len(all_dates), len(all_syms), len(features.columns)

    feat_arr = np.zeros((t_len, s_len, f_len), dtype=np.float32)
    valid_feat = np.zeros((t_len, s_len), dtype=bool)
    dt_codes = features.index.get_level_values("datetime").map(date_to_idx).to_numpy(dtype=np.int64)
    sym_codes = features.index.get_level_values("symbol").map(sym_to_idx).to_numpy(dtype=np.int64)
    feat_vals = np.nan_to_num(
        features.to_numpy(dtype=np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0
    )
    feat_vals = np.clip(feat_vals, -6.0, 6.0)
    feat_arr[dt_codes, sym_codes, :] = feat_vals
    valid_feat[dt_codes, sym_codes] = True

    train_elig = np.ones((t_len, s_len), dtype=bool)
    if "train_eligible" in market_df.columns:
        train_elig[:, :] = False
        tr_sub = market_df[["date", "symbol", "train_eligible"]].copy()
        tr_sub["datetime"] = pd.to_datetime(tr_sub["date"])
        tr_sub = tr_sub.loc[
            tr_sub["datetime"].isin(date_to_idx) & tr_sub["symbol"].isin(sym_to_idx)
        ]
        td_i = tr_sub["datetime"].map(date_to_idx).to_numpy(dtype=np.int64)
        ts_i = tr_sub["symbol"].map(sym_to_idx).to_numpy(dtype=np.int64)
        train_elig[td_i, ts_i] = tr_sub["train_eligible"].astype(bool).to_numpy()

    def _fill_labels(lbl_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        y_arr = np.full((t_len, s_len), np.nan, dtype=np.float32)
        ex_arr = np.full((t_len, s_len), -1, dtype=np.int32)
        sub_l = lbl_df.loc[
            lbl_df.index.get_level_values("datetime").isin(date_to_idx)
            & lbl_df.index.get_level_values("symbol").isin(sym_to_idx)
        ]
        d_i = sub_l.index.get_level_values("datetime").map(date_to_idx).to_numpy(dtype=np.int64)
        s_i = sub_l.index.get_level_values("symbol").map(sym_to_idx).to_numpy(dtype=np.int64)
        y_vals = sub_l["cs_label"].to_numpy(dtype=np.float32)
        y_arr[d_i, s_i] = y_vals
        ex_dt = pd.to_datetime(sub_l["exit_datetime"])
        # Map exit_datetime to index (if after last date, set to t_len so it is never leaked)
        ex_mapped = ex_dt.map(lambda x: date_to_idx.get(x, t_len) if pd.notna(x) else -1).to_numpy(
            dtype=np.int32
        )
        ex_arr[d_i, s_i] = ex_mapped
        return y_arr, ex_arr

    y5, ex5 = _fill_labels(labels_5d)
    y15, ex15 = _fill_labels(labels_15d)

    return DailySequenceDataset(
        dates=all_dates,
        symbols=all_syms,
        feature_names=list(features.columns),
        features=feat_arr,
        valid_feat=valid_feat,
        train_eligible=train_elig,
        label_5d=y5,
        label_15d=y15,
        exit_idx_5d=ex5,
        exit_idx_15d=ex15,
    )


def build_intraday_5m_waveform_tensors(
    bars_5m_root: Path,
    dates: list[pd.Timestamp],
    symbols: list[str],
    *,
    cache_path: Path | None = None,
    n_bars: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream 2020-2026 5-minute Parquet bars into compact `(T, S, 48, 6)` float16 waveforms.

    Channels (all strictly intraday causal, zero future leakage):
      0: 5m bar log return * 50
      1: (high - low) / open * 25
      2: (close / running_vwap - 1) * 25
      3: log1p(vol / running_mean_vol) - 0.7
      4: signed bar directional volume share * 48
      5: cumulative return from 09:30 open * 20
    """
    assert_simulation_safety()
    t_len, s_len = len(dates), len(symbols)
    if cache_path is not None and cache_path.is_file():
        z = np.load(cache_path)
        if z["waveforms"].shape == (t_len, s_len, n_bars, 6):
            print(
                f"  [CACHE HIT] 5m waveforms {z['waveforms'].shape} from {cache_path.name}",
                flush=True,
            )
            return z["waveforms"], z["valid"]

    date_str_to_idx = {ts.strftime("%Y-%m-%d"): i for i, ts in enumerate(dates)}
    sym_to_idx = {s: j for j, s in enumerate(symbols)}
    allowed_syms = set(symbols)
    allowed_dates = set(date_str_to_idx)

    waveforms = np.zeros((t_len, s_len, n_bars, 6), dtype=np.float16)
    wf_valid = np.zeros((t_len, s_len), dtype=bool)
    eps = 1e-8

    t0 = time.perf_counter()
    for yr in range(2020, 2027):
        yr_dir = bars_5m_root / str(yr)
        parts = sorted(yr_dir.glob("part_*.parquet"))
        if not parts:
            continue
        yr_days = {d for d in allowed_dates if d.startswith(str(yr))}
        if not yr_days:
            continue
        filled_yr = 0
        for p in parts:
            df_p = pd.read_parquet(
                p,
                columns=[
                    "date",
                    "symbol",
                    "timestamp",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "amount",
                ],
            )
            mask = df_p["date"].isin(yr_days) & df_p["symbol"].isin(allowed_syms)
            if not bool(mask.any()):
                continue
            sub = (
                df_p.loc[mask]
                .sort_values(["date", "symbol", "timestamp"], kind="mergesort")
                .reset_index(drop=True)
            )
            d_arr = sub["date"].to_numpy()
            s_arr = sub["symbol"].to_numpy()
            n_rows = len(sub)
            is_new = np.empty(n_rows, dtype=bool)
            is_new[0] = True
            if n_rows > 1:
                is_new[1:] = (d_arr[1:] != d_arr[:-1]) | (s_arr[1:] != s_arr[:-1])
            starts = np.flatnonzero(is_new)
            ends = np.append(starts[1:], n_rows)
            counts = ends - starts

            op = sub["open"].astype("float32").to_numpy()
            hi = sub["high"].astype("float32").to_numpy()
            lo = sub["low"].astype("float32").to_numpy()
            cl = sub["close"].astype("float32").to_numpy()
            vl = np.maximum(sub["volume"].astype("float32").to_numpy(), 0.0)
            am = np.maximum(sub["amount"].astype("float32").to_numpy(), 0.0)

            # Fast vectorized per-group processing for standard 48-bar groups!
            for g_i in range(len(starts)):
                st_i = int(starts[g_i])
                en_i = int(ends[g_i])
                cnt = int(counts[g_i])
                if cnt < 12:
                    continue
                d_i = date_str_to_idx[str(d_arr[st_i])]
                s_i = sym_to_idx[str(s_arr[st_i])]
                c_seg = cl[st_i:en_i]
                o_seg = op[st_i:en_i]
                h_seg = hi[st_i:en_i]
                l_seg = lo[st_i:en_i]
                v_seg = vl[st_i:en_i]
                a_seg = am[st_i:en_i]

                if cnt != n_bars:
                    idx_rs = np.linspace(0, cnt - 1, n_bars).astype(np.int64)
                    c_seg, o_seg = c_seg[idx_rs], o_seg[idx_rs]
                    h_seg, l_seg = h_seg[idx_rs], l_seg[idx_rs]
                    v_seg, a_seg = v_seg[idx_rs], a_seg[idx_rs]

                prev_c = np.empty(n_bars, dtype=np.float32)
                prev_c[0] = o_seg[0] if o_seg[0] > 0 else c_seg[0]
                prev_c[1:] = c_seg[:-1]
                ch0 = (
                    np.clip(np.log(np.maximum(c_seg, eps) / np.maximum(prev_c, eps)), -0.10, 0.10)
                    * 50.0
                )
                ch1 = np.clip((h_seg - l_seg) / np.maximum(o_seg, eps), 0.0, 0.15) * 25.0

                bar_typ = np.where((a_seg > 0) & (v_seg > 0), a_seg / np.maximum(v_seg, 1.0), c_seg)
                med_c = float(np.median(c_seg))
                if med_c > 0 and (50.0 < float(np.median(bar_typ)) / med_c < 150.0):
                    bar_typ = bar_typ / 100.0
                elif med_c > 0 and (
                    float(np.median(bar_typ)) / med_c < 0.2
                    or float(np.median(bar_typ)) / med_c > 5.0
                ):
                    bar_typ = c_seg
                cum_v = np.maximum(np.cumsum(v_seg), 1.0)
                run_vwap = np.cumsum(bar_typ * v_seg) / cum_v
                ch2 = np.clip(c_seg / np.maximum(run_vwap, eps) - 1.0, -0.12, 0.12) * 25.0

                run_mean_v = cum_v / np.arange(1, n_bars + 1, dtype=np.float32)
                ch3 = np.clip(np.log1p(v_seg / np.maximum(run_mean_v, 1.0)) - 0.7, -3.0, 3.0)

                ch4 = np.clip(
                    np.sign(c_seg - o_seg) * (v_seg / np.maximum(run_mean_v, 1.0)), -4.0, 4.0
                )
                day_o = o_seg[0] if o_seg[0] > 0 else c_seg[0]
                ch5 = np.clip(c_seg / np.maximum(day_o, eps) - 1.0, -0.12, 0.12) * 20.0

                mat = np.stack([ch0, ch1, ch2, ch3, ch4, ch5], axis=-1)
                waveforms[d_i, s_i] = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0).astype(
                    np.float16
                )
                wf_valid[d_i, s_i] = True
                filled_yr += 1
            del df_p, sub
        print(
            f"  [5m Waveforms {yr}] filled {filled_yr:,} stock-days "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        gc.collect()

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, waveforms=waveforms, valid=wf_valid)
        print(
            f"  Saved 5m waveform cache to {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)",
            flush=True,
        )
    return waveforms, wf_valid


def _build_torch_models_and_loss() -> dict[str, Any]:
    """Lazily define PyTorch architectures & Cross-Sectional IC+ListNet loss."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class CrossStockPrototypeAttention(nn.Module):
        """O(N * K) Market-Guided Cross-Sectional Stock Interaction (MASTER-inspired).

        Projects all N stocks on trading day `t` into `K` learned market/sector regime
        prototypes, aggregates the full cross-section, and broadcasts relative market
        context back to every individual stock via a gated residual update.
        """

        def __init__(self, dim: int, num_prototypes: int = 16, dropout: float = 0.2) -> None:
            super().__init__()
            self.prototypes = nn.Parameter(torch.randn(num_prototypes, dim) * 0.02)
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.k_proj = nn.Linear(dim, dim, bias=False)
            self.v_proj = nn.Linear(dim, dim, bias=False)
            self.out_proj = nn.Linear(dim, dim)
            self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
            self.norm = nn.LayerNorm(dim)
            self.drop = nn.Dropout(dropout)
            self.scale = 1.0 / math.sqrt(dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (N_stocks, D)
            n_stocks = x.size(0)
            if n_stocks < 4:
                return x
            k = self.k_proj(x)  # (N, D)
            v = self.v_proj(x)  # (N, D)
            # Prototype reads from all stocks on day t: (K, D) @ (D, N) -> (K, N)
            attn_in = torch.softmax(
                torch.matmul(self.prototypes, k.transpose(0, 1)) * self.scale, dim=-1
            )
            market_mem = torch.matmul(attn_in, v)  # (K, D)
            # Each stock queries market_mem: (N, D) @ (D, K) -> (N, K)
            q = self.q_proj(x)
            attn_out = torch.softmax(
                torch.matmul(q, market_mem.transpose(0, 1)) * self.scale, dim=-1
            )
            ctx = self.out_proj(torch.matmul(attn_out, market_mem))
            # Also subtract cross-sectional mean for explicit relative alpha encoding
            cs_mean = x.mean(dim=0, keepdim=True)
            rel_ctx = ctx - cs_mean
            g = self.gate(torch.cat([x, rel_ctx], dim=-1))
            return self.norm(x + self.drop(g * rel_ctx))

    class ALSTMMasterNet(nn.Module):
        def __init__(self, in_features: int, hidden_dim: int = 128, dropout: float = 0.25) -> None:
            super().__init__()
            # Learnable cross-sectional feature importance gate (MASTER-style)
            self.feat_gate = nn.Sequential(
                nn.Linear(in_features, in_features),
                nn.Sigmoid(),
            )
            self.in_proj = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
            )
            self.gru = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=2,
                batch_first=True,
                dropout=dropout,
            )
            self.temp_attn = nn.Linear(hidden_dim, 1)
            self.cs_attn = CrossStockPrototypeAttention(
                hidden_dim, num_prototypes=16, dropout=dropout
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 2),  # [pred_5d, pred_15d]
            )

        def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
            # x_seq: (N, L, F)
            g = 2.0 * self.feat_gate(x_seq[:, -1, :]).unsqueeze(1)
            h = self.in_proj(x_seq * g)
            out_seq, _ = self.gru(h)  # (N, L, D)
            w = torch.softmax(self.temp_attn(out_seq), dim=1)  # (N, L, 1)
            h_attn = (out_seq * w).sum(dim=1)
            h_last = out_seq[:, -1, :]
            h_cs = self.cs_attn(0.5 * (h_attn + h_last))
            return self.head(torch.cat([h_last, h_cs], dim=-1))

    class MultiScaleTCNTransformerNet(nn.Module):
        def __init__(self, in_features: int, hidden_dim: int = 128, dropout: float = 0.25) -> None:
            super().__init__()
            d_branch = hidden_dim // 2
            self.in_norm = nn.LayerNorm(in_features)
            self.conv_d1 = nn.Conv1d(in_features, d_branch, kernel_size=3, padding=2, dilation=1)
            self.conv_d2 = nn.Conv1d(in_features, d_branch, kernel_size=3, padding=4, dilation=2)
            self.conv_d4 = nn.Conv1d(in_features, d_branch, kernel_size=3, padding=8, dilation=4)
            self.merge = nn.Sequential(
                nn.Linear(d_branch * 3, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
            )
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=4,
                dim_feedforward=hidden_dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
            self.pos_emb = nn.Parameter(torch.randn(1, 32, hidden_dim) * 0.02)
            self.temp_attn = nn.Linear(hidden_dim, 1)
            self.cs_attn = CrossStockPrototypeAttention(
                hidden_dim, num_prototypes=16, dropout=dropout
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 2),
            )

        def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
            # x_seq: (N, L, F)
            seq_l = x_seq.size(1)
            xn = self.in_norm(x_seq).transpose(1, 2)  # (N, F, L)
            c1 = F.gelu(self.conv_d1(xn)[:, :, :seq_l])
            c2 = F.gelu(self.conv_d2(xn)[:, :, :seq_l])
            c4 = F.gelu(self.conv_d4(xn)[:, :, :seq_l])
            h = self.merge(torch.cat([c1, c2, c4], dim=1).transpose(1, 2))
            h = h + self.pos_emb[:, :seq_l, :]
            h = self.transformer(h)
            w = torch.softmax(self.temp_attn(h), dim=1)
            h_pool = (h * w).sum(dim=1)
            h_last = h[:, -1, :]
            h_cs = self.cs_attn(h_pool)
            return self.head(torch.cat([h_last, h_cs], dim=-1))

    class Intraday5mWaveformFusionNet(nn.Module):
        """End-to-end 5-day x 48-bar (240 bars) 5-minute 1D-CNN fused with daily context."""

        def __init__(self, in_features: int, hidden_dim: int = 128, dropout: float = 0.25) -> None:
            super().__init__()
            # Waveform CNN branch: (N, 6, 240) -> (N, hidden_dim)
            self.wf_conv = nn.Sequential(
                nn.Conv1d(6, 32, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm1d(32),
                nn.GELU(),
                nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Conv1d(64, hidden_dim, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
            )
            self.wf_se = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 4),
                nn.GELU(),
                nn.Linear(hidden_dim // 4, hidden_dim),
                nn.Sigmoid(),
            )
            self.wf_proj = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            # Daily sequence context branch: (N, L, F) -> (N, hidden_dim)
            self.daily_in = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.daily_gru = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=1,
                batch_first=True,
            )
            self.fusion_gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Sigmoid(),
            )
            self.cs_attn = CrossStockPrototypeAttention(
                hidden_dim, num_prototypes=16, dropout=dropout
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 2),
            )

        def forward(
            self,
            x_seq: torch.Tensor,
            wf_seq: torch.Tensor,
            wf_has_data: torch.Tensor,
        ) -> torch.Tensor:
            # x_seq: (N, L, F), wf_seq: (N, 240, 6), wf_has_data: (N, 1) float mask
            h_d, _ = self.daily_gru(self.daily_in(x_seq))
            d_emb = h_d[:, -1, :]

            w_in = wf_seq.transpose(1, 2)  # (N, 6, 240)
            w_feat = self.wf_conv(w_in)  # (N, D, 30)
            w_avg = w_feat.mean(dim=-1)
            w_max = w_feat.amax(dim=-1)
            se = self.wf_se(w_avg)
            wf_emb = self.wf_proj(torch.cat([w_avg * se, w_max * se], dim=-1)) * wf_has_data

            g = self.fusion_gate(torch.cat([d_emb, wf_emb], dim=-1))
            fused = d_emb + g * wf_emb
            h_cs = self.cs_attn(fused)
            return self.head(torch.cat([fused, h_cs], dim=-1))

    def cross_sectional_loss(
        preds: torch.Tensor,
        targets: torch.Tensor,
        *,
        listnet_weight: float = 0.25,
        huber_weight: float = 0.10,
        tau: float = 0.50,
    ) -> torch.Tensor:
        # Always compute loss in float32 for numerical stability under AMP
        p = preds.float()
        y = targets.float()
        p_c = p - p.mean()
        y_c = y - y.mean()
        p_std = torch.sqrt((p_c * p_c).mean() + 1e-6)
        y_std = torch.sqrt((y_c * y_c).mean() + 1e-6)
        p_z = p_c / p_std
        y_z = y_c / y_std
        ic = (p_z * y_z).mean()
        loss_ic = 1.0 - ic

        # Top-K emphasizing ListNet KL-divergence on clipped z-scores
        p_clip = torch.clamp(p_z, -4.0, 4.0) / tau
        y_clip = torch.clamp(y_z, -4.0, 4.0) / tau
        y_prob = torch.softmax(y_clip, dim=0)
        p_log_prob = torch.log_softmax(p_clip, dim=0)
        loss_listnet = -(y_prob * (p_log_prob - torch.log(y_prob + 1e-9))).sum()

        loss_huber = F.smooth_l1_loss(p_z, y_z, beta=1.0)
        return loss_ic + listnet_weight * loss_listnet + huber_weight * loss_huber

    return {
        "nn_alstm_master": ALSTMMasterNet,
        "nn_tcn_transformer": MultiScaleTCNTransformerNet,
        "nn_intraday5m_cnn": Intraday5mWaveformFusionNet,
        "cs_loss": cross_sectional_loss,
    }


def train_walk_forward_deep_alpha(
    dataset: DailySequenceDataset,
    config: DeepAlphaConfig,
    *,
    device_str: str | None = None,
    checkpoint_dir: Path | None = None,
    fold_indices: set[int] | None = None,
) -> tuple[pd.Series, dict[str, Any]]:
    """Train a GPU PyTorch model across strictly purged expanding walk-forward folds.

    Returns:
      - OOS score `pd.Series` indexed by `(datetime, symbol)` covering every test session
        through `dataset.dates[-1]`.
      - Training telemetry dictionary (device, fold val/test ICs, elapsed seconds).
    """
    assert_simulation_safety()
    import torch

    t_start = time.perf_counter()
    if device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    models_reg = _build_torch_models_and_loss()
    model_cls = models_reg[config.arch]
    cs_loss_fn = models_reg["cs_loss"]

    all_dates_py: list[date] = [ts.date() for ts in dataset.dates]
    date_to_idx = {ts.date(): i for i, ts in enumerate(dataset.dates)}
    embargo = config.label_horizon_sessions + 1
    wf_cfg = WalkForwardConfig(
        train_sessions=config.train_sessions,
        validation_sessions=config.validation_sessions,
        test_sessions=config.step_sessions,
        step_sessions=config.step_sessions,
        embargo_sessions=embargo,
        expanding_train=True,
    )
    splits = list(build_walk_forward_splits(all_dates_py, wf_cfg))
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
    last_te = splits[-1].test_end
    trailing = [d for d in all_dates_py if d > last_te]
    if trailing:
        sp_last = splits[-1]
        segments.append(
            (
                sp_last.train_start,
                sp_last.train_end,
                sp_last.validation_start,
                sp_last.validation_end,
                trailing[0],
                trailing[-1],
            )
        )

    t_len, s_len, f_len = dataset.features.shape
    seq_len = config.seq_len
    use_wf = config.arch == "nn_intraday5m_cnn"
    if use_wf and (dataset.waveforms_5m is None or dataset.waveform_valid is None):
        raise ValueError("nn_intraday5m_cnn requires waveforms_5m and waveform_valid on dataset")

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Keep full (T, S, F) feature tensor (~450 MB) resident on GPU to eliminate
    # per-day CPU slicing & PCIe copy overhead (~3x-5x faster on T4/L4/A100!).
    feat_dtype = amp_dtype if use_amp else torch.float32
    gpu_buf: dict[str, Any] = {
        "feat": torch.from_numpy(dataset.features).to(device=device, dtype=feat_dtype),
        "wf": None,
        "wfv": None,
    }
    if (
        use_wf
        and device.type == "cuda"
        and dataset.waveforms_5m is not None
        and dataset.waveform_valid is not None
    ):
        free_vram, _ = torch.cuda.mem_get_info(device)
        if dataset.waveforms_5m.nbytes + 3_500_000_000 < free_vram:
            gpu_buf["wf"] = torch.from_numpy(dataset.waveforms_5m).to(
                device=device, dtype=torch.float16
            )
            gpu_buf["wfv"] = torch.from_numpy(dataset.waveform_valid).to(device=device)
            print(
                f"  [GPU VRAM RESIDENT] waveforms_5m={gpu_buf['wf'].nbytes / 1e9:.2f} GB "
                f"pinned in VRAM!",
                flush=True,
            )

    def _slice_day_sym_t(d_idx: int, sym_ids: np.ndarray, sym_t: Any) -> tuple[Any, ...]:
        feat_t = gpu_buf["feat"]
        lo_t = d_idx - seq_len + 1
        if lo_t >= 0:
            x_t = feat_t[lo_t : d_idx + 1, sym_t, :].transpose(0, 1).contiguous()
        else:
            pad_len = -lo_t
            head = feat_t[0:1, sym_t, :].expand(pad_len, -1, -1)
            tail = feat_t[0 : d_idx + 1, sym_t, :]
            x_t = torch.cat([head, tail], dim=0).transpose(0, 1).contiguous()
        if not use_wf:
            return sym_ids, x_t, None, None

        k_d = config.intraday_days
        lo_w = d_idx - k_d + 1
        wf_t_buf = gpu_buf["wf"]
        wfv_t_buf = gpu_buf["wfv"]
        if wf_t_buf is not None and wfv_t_buf is not None:
            if lo_w >= 0:
                w_sub = wf_t_buf[lo_w : d_idx + 1, sym_t]
                wv_sub = wfv_t_buf[lo_w : d_idx + 1, sym_t]
            else:
                p_w = -lo_w
                w_sub = torch.cat(
                    [
                        torch.zeros(
                            (p_w, len(sym_ids), 48, 6), device=device, dtype=torch.float16
                        ),
                        wf_t_buf[0 : d_idx + 1, sym_t],
                    ],
                    dim=0,
                )
                wv_sub = torch.cat(
                    [
                        torch.zeros((p_w, len(sym_ids)), device=device, dtype=torch.bool),
                        wfv_t_buf[0 : d_idx + 1, sym_t],
                    ],
                    dim=0,
                )
            w_t = (
                w_sub.permute(1, 0, 2, 3)
                .reshape(len(sym_ids), k_d * 48, 6)
                .to(dtype=feat_dtype)
                .contiguous()
            )
            wv_t = wv_sub.any(dim=0).to(dtype=feat_dtype).unsqueeze(1)
            return sym_ids, x_t, w_t, wv_t

        assert dataset.waveforms_5m is not None and dataset.waveform_valid is not None
        if lo_w >= 0:
            w_np = dataset.waveforms_5m[lo_w : d_idx + 1, sym_ids, :, :]
            wv_np = dataset.waveform_valid[lo_w : d_idx + 1, sym_ids]
        else:
            p_w = -lo_w
            w_np = np.concatenate(
                [
                    np.zeros((p_w, len(sym_ids), 48, 6), dtype=np.float16),
                    dataset.waveforms_5m[0 : d_idx + 1, sym_ids, :, :],
                ],
                axis=0,
            )
            wv_np = np.concatenate(
                [
                    np.zeros((p_w, len(sym_ids)), dtype=bool),
                    dataset.waveform_valid[0 : d_idx + 1, sym_ids],
                ],
                axis=0,
            )
        w_np = w_np.transpose(1, 0, 2, 3).reshape(len(sym_ids), k_d * 48, 6)
        has_wf = wv_np.any(axis=0).astype(np.float32)[:, None]
        w_t = torch.from_numpy(np.ascontiguousarray(w_np)).to(
            device, dtype=feat_dtype, non_blocking=True
        )
        wv_t = torch.from_numpy(has_wf).to(device, dtype=feat_dtype, non_blocking=True)
        return sym_ids, x_t, w_t, wv_t

    def _slice_day(d_idx: int, mask_s: np.ndarray) -> tuple[Any, ...]:
        sym_ids = np.flatnonzero(mask_s)
        sym_t = torch.from_numpy(sym_ids).to(device=device, dtype=torch.long)
        return _slice_day_sym_t(d_idx, sym_ids, sym_t)

    def _forward_model(model: Any, x_t: Any, w_t: Any, wv_t: Any) -> Any:
        if use_wf:
            return model(x_t, w_t, wv_t)
        return model(x_t)

    def _cs_zscore_np(arr: np.ndarray) -> np.ndarray:
        m = float(np.mean(arr))
        s = float(np.std(arr)) + 1e-8
        return np.clip((arr - m) / s, -5.0, 5.0)

    def _eval_days_ic(model: Any, day_indices: list[int], cutoff_idx: int) -> float:
        model.eval()
        ics: list[float] = []
        with torch.no_grad():
            for d_i in day_indices:
                m_s = (
                    dataset.valid_feat[d_i]
                    & np.isfinite(dataset.label_5d[d_i])
                    & (dataset.exit_idx_5d[d_i] >= 0)
                    & (dataset.exit_idx_5d[d_i] < cutoff_idx)
                )
                if int(m_s.sum()) < 32:
                    continue
                sym_ids, x_t, w_t, wv_t = _slice_day(d_i, m_s)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out = _forward_model(model, x_t, w_t, wv_t)
                pred = out[:, 0].float().cpu().numpy()
                y5 = dataset.label_5d[d_i, sym_ids]
                p_c = pred - pred.mean()
                y_c = y5 - y5.mean()
                denom = float(np.sqrt((p_c * p_c).mean() * (y_c * y_c).mean())) + 1e-12
                ic_val = float((p_c * y_c).mean() / denom)
                if np.isfinite(ic_val):
                    ics.append(ic_val)
        return float(np.mean(ics)) if ics else -1.0

    pred_rows_dt: list[pd.Timestamp] = []
    pred_rows_sym: list[str] = []
    pred_rows_val: list[float] = []
    fold_logs: list[dict[str, Any]] = []

    print(
        f"\n>>> GPU Deep Alpha [{config.arch}] on {device} "
        f"(amp={amp_dtype if use_amp else 'off'}) | "
        f"T={t_len}, S={s_len}, F={f_len}, folds={len(segments)}, seeds={config.seeds}",
        flush=True,
    )

    for fold_idx, (tr_s, tr_e, va_s, va_e, te_s, te_e) in enumerate(segments):
        if fold_indices is not None and fold_idx not in fold_indices:
            continue
        # Instant preemption-proof resume from per-fold Drive checkpoint!
        fold_pq = checkpoint_dir / f"fold_{fold_idx:02d}.parquet" if checkpoint_dir else None
        fold_js = checkpoint_dir / f"fold_{fold_idx:02d}.json" if checkpoint_dir else None
        if fold_pq is not None and fold_js is not None and fold_pq.is_file() and fold_js.is_file():
            df_f = pd.read_parquet(fold_pq)
            f_log = json.loads(fold_js.read_text("utf-8"))
            pred_rows_dt.extend(pd.to_datetime(df_f["datetime"]).tolist())
            pred_rows_sym.extend(df_f["symbol"].astype(str).tolist())
            pred_rows_val.extend(df_f["score"].astype(float).tolist())
            fold_logs.append(f_log)
            print(
                f"  [FOLD RESUME {fold_idx + 1:2d}/{len(segments)}] {te_s}..{te_e} | "
                f"OOS_test_IC={f_log.get('oos_test_ic'):+.4f} (cached)",
                flush=True,
            )
            continue

        t_f = time.perf_counter()
        tr_start_i = date_to_idx[tr_s]
        tr_end_i = date_to_idx[tr_e]
        va_start_i = date_to_idx[va_s]
        va_end_i = date_to_idx[va_e]
        te_start_i = date_to_idx[te_s]
        te_end_i = date_to_idx[te_e]

        # Strictly purged day indices: train days strictly inside [tr_s, tr_e] with exit < va_s
        # Val days inside [va_s, va_e] with exit < te_s
        train_days = [
            d_i
            for d_i in range(max(seq_len - 1, tr_start_i), tr_end_i + 1)
            if int(
                (
                    dataset.valid_feat[d_i]
                    & dataset.train_eligible[d_i]
                    & np.isfinite(dataset.label_5d[d_i])
                    & (dataset.exit_idx_5d[d_i] >= 0)
                    & (dataset.exit_idx_5d[d_i] < va_start_i)
                ).sum()
            )
            >= 32
        ]
        val_days = [
            d_i
            for d_i in range(va_start_i, va_end_i + 1)
            if int(
                (
                    dataset.valid_feat[d_i]
                    & np.isfinite(dataset.label_5d[d_i])
                    & (dataset.exit_idx_5d[d_i] >= 0)
                    & (dataset.exit_idx_5d[d_i] < te_start_i)
                ).sum()
            )
            >= 32
        ]
        test_days = list(range(te_start_i, te_end_i + 1))
        if not train_days or not test_days:
            continue

        # Recency day weights (decaying backward from tr_end_i)
        day_weights = {
            d_i: float(0.5 ** (max(0, tr_end_i - d_i) / max(config.recency_halflife_sessions, 1.0)))
            for d_i in train_days
        }

        # Precompute per-day GPU indices & labels ONCE per fold (eliminates repeated NumPy/PCIe
        # work across all epochs & seeds -> 2x faster training!).
        train_day_cache: list[tuple[int, np.ndarray, Any, Any, Any, Any, float]] = []
        for d_i in train_days:
            m_5 = (
                dataset.valid_feat[d_i]
                & dataset.train_eligible[d_i]
                & np.isfinite(dataset.label_5d[d_i])
                & (dataset.exit_idx_5d[d_i] >= 0)
                & (dataset.exit_idx_5d[d_i] < va_start_i)
            )
            if int(m_5.sum()) < 32:
                continue
            s_ids = np.flatnonzero(m_5)
            s_t = torch.from_numpy(s_ids).to(device=device, dtype=torch.long)
            y5_t = torch.from_numpy(dataset.label_5d[d_i, s_ids]).to(device=device)
            m_15_sub = (
                np.isfinite(dataset.label_15d[d_i, s_ids])
                & (dataset.exit_idx_15d[d_i, s_ids] >= 0)
                & (dataset.exit_idx_15d[d_i, s_ids] < va_start_i)
            )
            if int(m_15_sub.sum()) >= 32:
                idx15_t = torch.from_numpy(np.flatnonzero(m_15_sub)).to(
                    device=device, dtype=torch.long
                )
                y15_t = torch.from_numpy(dataset.label_15d[d_i, s_ids[m_15_sub]]).to(device=device)
            else:
                idx15_t = None
                y15_t = None
            train_day_cache.append((d_i, s_ids, s_t, y5_t, idx15_t, y15_t, day_weights[d_i]))

        # Accumulate multi-seed predictions across test_days
        fold_test_preds: dict[int, list[np.ndarray]] = {d_i: [] for d_i in test_days}
        fold_test_syms: dict[int, np.ndarray] = {}
        seed_val_ics: list[float] = []
        accum_steps = max(1, config.grad_accum_days)
        val_every = max(1, config.val_every_epochs)

        for seed in config.seeds:
            torch.manual_seed(seed + fold_idx * 31)
            np.random.seed(seed + fold_idx * 31)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed + fold_idx * 31)

            model = model_cls(
                in_features=f_len,
                hidden_dim=config.hidden_dim,
                dropout=config.dropout,
            ).to(device)
            opt = torch.optim.AdamW(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=config.max_epochs, eta_min=1e-5
            )
            scaler = torch.amp.GradScaler(
                device="cuda", enabled=(use_amp and amp_dtype == torch.float16)
            )

            best_val_ic = -999.0
            best_state: dict[str, Any] | None = None
            no_imp = 0
            rng_order = np.random.default_rng(seed + fold_idx * 97)
            w2 = config.secondary_horizon_weight

            for ep in range(config.max_epochs):
                model.train()
                order = rng_order.permutation(len(train_day_cache))
                opt.zero_grad(set_to_none=True)
                pending = 0
                for step_i, pos_i in enumerate(order):
                    d_i, s_ids, s_t, y5_t, idx15_t, y15_t, dw = train_day_cache[int(pos_i)]
                    _, x_t, w_t, wv_t = _slice_day_sym_t(d_i, s_ids, s_t)
                    with torch.amp.autocast(
                        device_type=device.type, dtype=amp_dtype, enabled=use_amp
                    ):
                        out = _forward_model(model, x_t, w_t, wv_t)
                        loss_5 = cs_loss_fn(
                            out[:, 0],
                            y5_t,
                            listnet_weight=config.listnet_weight,
                            huber_weight=config.huber_weight,
                            tau=config.listnet_temp,
                        )
                        if idx15_t is not None and y15_t is not None:
                            loss_15 = cs_loss_fn(
                                out[idx15_t, 1],
                                y15_t,
                                listnet_weight=config.listnet_weight,
                                huber_weight=config.huber_weight,
                                tau=config.listnet_temp,
                            )
                            loss = ((1.0 - w2) * loss_5 + w2 * loss_15) * (dw / accum_steps)
                        else:
                            loss = loss_5 * (dw / accum_steps)

                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    pending += 1

                    if pending >= accum_steps or step_i == len(order) - 1:
                        if scaler.is_enabled():
                            scaler.unscale_(opt)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            scaler.step(opt)
                            scaler.update()
                        else:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            opt.step()
                        opt.zero_grad(set_to_none=True)
                        pending = 0

                sched.step()
                should_val = ((ep + 1) % val_every == 0) or (ep == config.max_epochs - 1)
                if not should_val:
                    continue
                v_ic = _eval_days_ic(model, val_days, cutoff_idx=te_start_i) if val_days else 0.0
                if v_ic > best_val_ic:
                    best_val_ic = v_ic
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= config.patience:
                        break

            if best_state is not None:
                model.load_state_dict(best_state)
            seed_val_ics.append(best_val_ic)

            # Inference on strictly OOS test days
            model.eval()
            w2 = config.secondary_horizon_weight
            with torch.no_grad():
                for d_i in test_days:
                    m_te = dataset.valid_feat[d_i]
                    if not bool(m_te.any()):
                        continue
                    sym_ids, x_t, w_t, wv_t = _slice_day(d_i, m_te)
                    with torch.amp.autocast(
                        device_type=device.type, dtype=amp_dtype, enabled=use_amp
                    ):
                        out = _forward_model(model, x_t, w_t, wv_t)
                    out_np = out.float().cpu().numpy()
                    p5_z = _cs_zscore_np(out_np[:, 0])
                    p15_z = _cs_zscore_np(out_np[:, 1])
                    sc_comb = _cs_zscore_np((1.0 - w2) * p5_z + w2 * p15_z)
                    fold_test_preds[d_i].append(sc_comb)
                    fold_test_syms[d_i] = sym_ids

            del model, opt, sched, best_state
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Blend across seeds and measure fold OOS test IC
        fold_test_ics: list[float] = []
        fold_dt_buf: list[pd.Timestamp] = []
        fold_sym_buf: list[str] = []
        fold_val_buf: list[float] = []
        for d_i in test_days:
            if not fold_test_preds[d_i]:
                continue
            sym_ids = fold_test_syms[d_i]
            avg_sc = _cs_zscore_np(np.mean(np.stack(fold_test_preds[d_i], axis=0), axis=0))
            ts_d = dataset.dates[d_i]
            for s_idx, val_s in zip(sym_ids, avg_sc, strict=False):
                fold_dt_buf.append(ts_d)
                fold_sym_buf.append(dataset.symbols[int(s_idx)])
                fold_val_buf.append(float(val_s))

            y5_te = dataset.label_5d[d_i, sym_ids]
            fin = np.isfinite(y5_te)
            if int(fin.sum()) >= 32:
                p_c = avg_sc[fin] - avg_sc[fin].mean()
                y_c = y5_te[fin] - y5_te[fin].mean()
                denom = float(np.sqrt((p_c * p_c).mean() * (y_c * y_c).mean())) + 1e-12
                fold_test_ics.append(float((p_c * y_c).mean() / denom))

        pred_rows_dt.extend(fold_dt_buf)
        pred_rows_sym.extend(fold_sym_buf)
        pred_rows_val.extend(fold_val_buf)

        mean_val = float(np.mean(seed_val_ics)) if seed_val_ics else 0.0
        mean_te = float(np.mean(fold_test_ics)) if fold_test_ics else 0.0
        f_log = {
            "fold": fold_idx,
            "test_start": str(te_s),
            "test_end": str(te_e),
            "train_days": len(train_days),
            "val_ic": round(mean_val, 5),
            "oos_test_ic": round(mean_te, 5),
            "elapsed_s": round(time.perf_counter() - t_f, 1),
        }
        fold_logs.append(f_log)
        if fold_pq is not None and fold_js is not None and fold_dt_buf:
            tmp_pq = fold_pq.with_suffix(".tmp.parquet")
            tmp_js = fold_js.with_suffix(".tmp.json")
            pd.DataFrame(
                {
                    "datetime": fold_dt_buf,
                    "symbol": fold_sym_buf,
                    "score": np.asarray(fold_val_buf, dtype=np.float32),
                }
            ).to_parquet(tmp_pq, index=False, compression="zstd")
            tmp_pq.replace(fold_pq)
            tmp_js.write_text(json.dumps(f_log, indent=2), encoding="utf-8")
            tmp_js.replace(fold_js)
        print(
            f"  [Fold {fold_idx + 1:2d}/{len(segments)}] {te_s}..{te_e} | "
            f"val_IC={mean_val:+.4f} | OOS_test_IC={mean_te:+.4f} | "
            f"{time.perf_counter() - t_f:.1f}s (saved)",
            flush=True,
        )

    gpu_buf.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    score_series = pd.Series(
        pred_rows_val,
        index=pd.MultiIndex.from_arrays(
            [pred_rows_dt, pred_rows_sym], names=["datetime", "symbol"]
        ),
        name="score",
        dtype=np.float32,
    ).sort_index()
    score_series = score_series[~score_series.index.duplicated(keep="last")]

    mean_oos_ic = float(np.mean([f["oos_test_ic"] for f in fold_logs if f["oos_test_ic"] != 0.0]))
    telemetry = {
        "arch": config.arch,
        "feature_set": config.feature_set,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "total_rows": int(len(score_series)),
        "max_dt": str(score_series.index.get_level_values("datetime").max()),
        "mean_oos_test_ic": round(mean_oos_ic, 5),
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
        "folds": fold_logs,
    }
    print(
        f"=== DONE [{config.arch}] rows={len(score_series):,} | mean_OOS_IC={mean_oos_ic:+.5f} | "
        f"elapsed={telemetry['elapsed_seconds']}s ===",
        flush=True,
    )
    return score_series, telemetry
