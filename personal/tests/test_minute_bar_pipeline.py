"""Unit tests for streaming Baidu minute-bar ETL, HF16 factors, Alpha64, and intraday execution."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from qtrade.research.minute_bar_pipeline import (
    HF16_MICROSTRUCTURE_FACTORS,
    IntradayExecutionConfig,
    attach_hf_microstructure_to_daily_panel,
    canonicalize_cn_symbol,
    clean_baidu_daily_zip_to_parquet,
    clean_baidu_minute_zip_to_parquet,
    compute_intraday_microstructure_daily_factors,
    simulate_intraday_execution_vs_open,
)
from qtrade.research.strategy_optimization import (
    ALPHA64_HF_FACTORS,
    SignalEngineConfig,
    compute_factor_panel,
)


def _build_synthetic_baidu_minute_day(day_yyyymmdd: str) -> pd.DataFrame:
    """Build a daily Parquet matching the exact Baidu `1m_price` / `5m_price` schema."""
    iso_day = f"{day_yyyymmdd[:4]}-{day_yyyymmdd[4:6]}-{day_yyyymmdd[6:8]}"
    times = [
        f"{iso_day} 09:30:00",
        f"{iso_day} 09:35:00",
        f"{iso_day} 09:45:00",
        f"{iso_day} 10:00:00",
        f"{iso_day} 12:15:00",  # Invalid lunch break bar -> must be filtered out!
        f"{iso_day} 13:30:00",
        f"{iso_day} 14:30:00",
        f"{iso_day} 14:55:00",
        f"{iso_day} 15:00:00",
    ]
    rows = []
    for code, base_px in [("000001.SZ", 11.50), ("600519.SH", 1520.0), ("830799.BJ", 15.2)]:
        for idx, t_str in enumerate(times):
            px = base_px * (1.0 + 0.002 * np.sin(idx + 1))
            vol_hands = 500 + idx * 50  # Recorded in `手` (100 shares), per README.md!
            amt_cny = px * (vol_hands * 100.0)
            rows.append(
                {
                    "code": code,
                    "trade_time": t_str,
                    "date": day_yyyymmdd,
                    "open": round(px * 0.999, 3),
                    "high": round(px * 1.002, 3),
                    "low": round(px * 0.997, 3),
                    "close": round(px, 3),
                    "pre_close": round(base_px, 3),
                    "change": round(px - base_px, 3),
                    "pct_chg": round((px / base_px - 1.0) * 100.0, 3),
                    "vol": int(vol_hands),
                    "amount": round(amt_cny, 2),
                }
            )
    return pd.DataFrame(rows)


def test_canonicalize_cn_symbol_variants() -> None:
    assert canonicalize_cn_symbol("000001.SZ") == "sz000001"
    assert canonicalize_cn_symbol("600519.XSHG") == "sh600519"
    assert canonicalize_cn_symbol("SH510300") == "sh510300"
    assert canonicalize_cn_symbol("830799.BJ") == "bj830799"
    assert canonicalize_cn_symbol("601318") == "sh601318"
    assert canonicalize_cn_symbol("399006", allow_index=True) == "sz399006"


def test_clean_baidu_minute_zip_streams_parquet_and_hf16(tmp_path: Path) -> None:
    zip_file = tmp_path / "2026.zip"
    with zipfile.ZipFile(zip_file, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Include the junk ad image seen in Baidu Netdisk folders
        zf.writestr("00.新人首单免费打印可顺丰包邮.jpg", b"\xff\xd8\xff\xe0JFIF_AD")
        for day in ("20260105", "20260106"):
            df_day = _build_synthetic_baidu_minute_day(day)
            buf = io.BytesIO()
            pq.write_table(pa.Table.from_pandas(df_day, preserve_index=False), buf)
            zf.writestr(f"{day}.parquet", buf.getvalue())

    out_dir = tmp_path / "cleaned_minute"
    allowed = {"sz000001", "sh600519"}  # Exclude BSE bj830799
    receipt = clean_baidu_minute_zip_to_parquet(
        zip_file,
        out_dir,
        frequency="5m",
        allowed_symbols=allowed,
        flush_row_threshold=10,
        compute_hf_factors=True,
    )

    # 2 days * 2 allowed symbols * 8 valid session bars (12:15 lunch bar dropped) = 32 rows
    assert receipt.total_clean_rows == 32
    assert receipt.unique_symbols == 2
    assert receipt.skipped_entries >= 1  # Ad .jpg skipped
    assert receipt.hf_factor_parquet is not None
    assert len(receipt.output_parquet_files) >= 1

    bars_df = pd.concat(
        [pd.read_parquet(p) for p in receipt.output_parquet_files], ignore_index=True
    )
    assert set(bars_df["symbol"].unique()) == {"sz000001", "sh600519"}
    # Verify `vol` was auto-converted from 100-share lots (`手`) to shares (`股`)
    vwap_ratio = (bars_df["amount"] / (bars_df["volume"] * bars_df["close"])).median()
    assert 0.98 < vwap_ratio < 1.02

    hf_df = pd.read_parquet(receipt.hf_factor_parquet)
    assert len(hf_df) == 4  # 2 dates * 2 symbols
    for col in HF16_MICROSTRUCTURE_FACTORS:
        assert col in hf_df.columns
        assert bool(np.isfinite(hf_df[col]).all())


def test_clean_legacy_gbk_csv_zip_and_daily_zip(tmp_path: Path) -> None:
    csv_zip = tmp_path / "legacy_2025.zip"
    csv_text = (
        "日期,时间,开盘,最高,最低,收盘,成交量,成交额\n"
        "2025-04-15,0931,10.00,10.10,9.98,10.05,10000,100500\n"
        "2025-04-15,1000,10.05,10.20,10.02,10.18,15000,152700\n"
        "2025-04-15,1430,10.18,10.22,10.10,10.12,12000,121440\n"
        "2025-04-15,1500,10.12,10.16,10.08,10.15,20000,203000\n"
    )
    with zipfile.ZipFile(csv_zip, "w") as zf:
        zf.writestr("sh600036.csv", csv_text.encode("gb18030"))

    rec = clean_baidu_minute_zip_to_parquet(csv_zip, tmp_path / "out_csv", frequency="1m")
    assert rec.total_clean_rows == 4
    assert rec.unique_symbols == 1

    # Daily 1d_price zip cleaner test
    daily_zip = tmp_path / "1d_2026.zip"
    d_df = pd.DataFrame(
        {
            "code": ["000001.SZ", "600519.SH"],
            "date": ["20260105", "20260105"],
            "open": [11.42, 1500.0],
            "close": [11.50, 1510.0],
            "vwap": [11.4619, 1506.2],
            "adj_factor": [134.5794, 12.34],
        }
    )
    with zipfile.ZipFile(daily_zip, "w") as zf:
        buf = io.BytesIO()
        pq.write_table(pa.Table.from_pandas(d_df, preserve_index=False), buf)
        zf.writestr("20260105.parquet", buf.getvalue())

    d_res = clean_baidu_daily_zip_to_parquet(daily_zip, tmp_path / "daily_2026.parquet")
    assert d_res["rows"] == 2
    loaded_d = pd.read_parquet(d_res["output_parquet"])
    assert list(loaded_d["date"].unique()) == ["2026-01-05"]
    assert set(loaded_d["symbol"]) == {"sz000001", "sh600519"}


def test_simulate_intraday_execution_enforces_t1_and_avoids_gap_trap() -> None:
    # Construct a classic opening bull-trap (+4.8% gap-up open at 10.48, fading below VWAP to 10.12)
    ts = pd.date_range("2026-01-06 09:30:00", periods=24, freq="1min")
    prices = np.concatenate([np.linspace(10.48, 10.22, 6), np.linspace(10.20, 10.08, 18)])
    bars = pd.DataFrame(
        {
            "symbol": "sh600036",
            "date": "2026-01-06",
            "timestamp": ts,
            "open": prices,
            "high": prices + 0.02,
            "low": prices - 0.02,
            "close": prices,
            "volume": np.full(24, 20_000.0),
            "amount": prices * 20_000.0,
        }
    )
    orders = [
        {"execution_date": "2026-01-06", "symbol": "sh600036", "side": "BUY", "quantity": 2000},
        # T+1 locked position (0 prior sellable shares) -> MUST NOT execute any SELL!
        {"execution_date": "2026-01-06", "symbol": "sh600036", "side": "SELL", "quantity": 1000},
    ]
    sim = simulate_intraday_execution_vs_open(
        bars,
        orders,
        prior_close_map={"sh600036": 10.00},
        prior_sellable_qty={"sh600036": 0},
        config=IntradayExecutionConfig(buy_slice_end_minute_idx=24, buy_twap_slices=4),
    )
    # Only the BUY order executes; the T+0 locked SELL is strictly blocked!
    assert sim["order_count"] == 1
    buy_res = sim["orders"][0]
    assert buy_res["side"] == "BUY"
    assert buy_res["execution_reason"] == "ANTI_GAP_TRAP_DELAYED_TWAP"
    assert buy_res["smart_intraday_px"] < buy_res["open_exec_px"]
    assert buy_res["net_improvement_cny"] > 300.0


def test_alpha64_hf_microstructure_factor_panel_integration() -> None:
    dates = pd.bdate_range("2025-01-02", periods=140)
    rng = np.random.default_rng(42)
    d_rows = []
    m_rows = []
    for sym in ("sh510300", "sh600036", "sz000001", "sh600519"):
        px = 20.0
        for dt in dates:
            px *= float(1.0 + rng.normal(0.0005, 0.015))
            d_str = dt.strftime("%Y-%m-%d")
            vol_d = float(1_000_000.0 + rng.uniform(0.0, 500_000.0))
            d_rows.append(
                {
                    "date": d_str,
                    "symbol": sym,
                    "hfq_open": px * 0.998,
                    "hfq_high": px * 1.01,
                    "hfq_low": px * 0.99,
                    "hfq_close": px,
                    "raw_close": px,
                    "volume": vol_d,
                    "amount": px * vol_d,
                }
            )
            for m_i, hm in enumerate(("09:35:00", "10:00:00", "14:00:00", "14:30:00", "15:00:00")):
                mp = px * (1.0 + 0.001 * (m_i - 2))
                m_rows.append(
                    {
                        "symbol": sym,
                        "date": d_str,
                        "timestamp": pd.Timestamp(f"{d_str} {hm}"),
                        "open": mp * 0.999,
                        "high": mp * 1.002,
                        "low": mp * 0.998,
                        "close": mp,
                        "volume": 200_000.0,
                        "amount": mp * 200_000.0,
                    }
                )

    daily_df = pd.DataFrame(d_rows)
    # Truncate minute bars 15 sessions before daily_df ends to verify post-archive continuity!
    cutoff_day = dates[-16].strftime("%Y-%m-%d")
    m_sub = [r for r in m_rows if r["date"] <= cutoff_day]
    hf_df = compute_intraday_microstructure_daily_factors(pd.DataFrame(m_sub))
    joined = attach_hf_microstructure_to_daily_panel(daily_df, hf_df)
    assert all(col in joined.columns for col in HF16_MICROSTRUCTURE_FACTORS)

    cfg = SignalEngineConfig(
        feature_set="alpha64_hf_microstructure",
        train_sessions=25,
        validation_sessions=20,
        step_sessions=20,
    )
    panel = compute_factor_panel(
        daily_df,
        feature_set=cfg.feature_set,
        benchmark_symbol="sh510300",
        external_context={"hf_factors_df": hf_df},
    )
    assert tuple(panel.columns) == ALPHA64_HF_FACTORS
    assert len(panel.columns) == 64

    from qtrade.research.strategy_optimization import WalkForwardSignalEngine

    pit_df = pd.DataFrame(
        {
            "symbol": ["sh600036", "sz000001", "sh600519", "sh510300"],
            "sw_l1_index_code": ["801780", "801780", "801120", "801780"],
            "sw_l1_name": ["银行", "银行", "食品饮料", "银行"],
            "start_date": ["2010-01-01"] * 4,
        }
    )
    scores, _ = WalkForwardSignalEngine(cfg).generate_signals(
        daily_df,
        benchmark_symbol="sh510300",
        tradable_symbols=["sh600036", "sz000001", "sh600519"],
        external_context={"hf_factors_df": hf_df, "pit_industry_df": pit_df},
    )
    # Must continue producing valid signals right up to the final daily session!
    assert scores.index.get_level_values("datetime").max() == pd.Timestamp(dates[-1])

    # Verify v5 (`alpha_v5_hf_fund`: 48 + Top-8 HF + 8 Fundamental Indicators = 64 features)
    ind_rows = []
    for sym in ("sh510300", "sh600036", "sz000001", "sh600519"):
        for dt in dates[:-15]:
            ind_rows.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "symbol": sym,
                    "pe_ttm": 12.5,
                    "pb": 1.4,
                    "ps_ttm": 2.1,
                    "dv_ttm": 3.2,
                    "turnover_rate_f": float(1.5 + rng.uniform(0.0, 2.0)),
                    "volume_ratio": float(0.8 + rng.uniform(0.0, 0.8)),
                    "log_cmv": 15.2,
                }
            )
    ind_df = pd.DataFrame(ind_rows)
    cfg_v5 = SignalEngineConfig(
        feature_set="alpha_v5_hf_fund",
        model_family="lgbm_xgb_cat_ridge",
        train_sessions=25,
        validation_sessions=20,
        step_sessions=20,
    )
    v5_scores, v5_imp = WalkForwardSignalEngine(cfg_v5).generate_signals(
        daily_df,
        benchmark_symbol="sh510300",
        tradable_symbols=["sh600036", "sz000001", "sh600519"],
        external_context={
            "hf_factors_df": hf_df,
            "stock_indicator_df": ind_df,
            "pit_industry_df": pit_df,
        },
    )
    assert len(v5_imp) == 64
    assert v5_scores.index.get_level_values("datetime").max() == pd.Timestamp(dates[-1])

    # Verify v6 (`alpha_v6_compact_smart`: 48 non-diluted elite features + HF2 2nd-gen factors)
    from qtrade.research.minute_bar_pipeline import (
        HF2_SMART_MICROSTRUCTURE_FACTORS,
        compute_hf2_smart_daily_factors,
    )

    hf2_df = compute_hf2_smart_daily_factors(pd.DataFrame(m_sub))
    assert all(col in hf2_df.columns for col in HF2_SMART_MICROSTRUCTURE_FACTORS)
    assert len(hf2_df) == len(hf_df)
    cfg_v6 = SignalEngineConfig(
        feature_set="alpha_v6_compact_smart",
        model_family="lgbm_xgb_cat_ridge",
        lgbm_loss="regression",
        train_sessions=25,
        validation_sessions=20,
        step_sessions=20,
    )
    v6_scores, v6_imp = WalkForwardSignalEngine(cfg_v6).generate_signals(
        daily_df,
        benchmark_symbol="sh510300",
        tradable_symbols=["sh600036", "sz000001", "sh600519"],
        external_context={
            "hf_factors_df": hf_df,
            "stock_indicator_df": ind_df,
            "hf2_factors_df": hf2_df,
            "pit_industry_df": pit_df,
        },
    )
    assert len(v6_imp) == 48
    assert v6_scores.index.get_level_values("datetime").max() == pd.Timestamp(dates[-1])
