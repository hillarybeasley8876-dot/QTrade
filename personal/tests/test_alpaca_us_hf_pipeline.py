"""Unit tests for Alpaca Market Data v2 US HF Pipeline (offline synthetic verification)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest


def _load_mod():
    p = Path(__file__).resolve().parents[1] / "scripts/run_alpaca_us_hf_pipeline.py"
    spec = importlib.util.spec_from_file_location("run_alpaca_us_hf_pipeline", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_alpaca_requires_env_credentials_never_hardcoded(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_mod()
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError, match="Missing Alpaca Market Data credentials"):
        mod.get_alpaca_headers()


def test_extract_us_hf_daily_factors_from_synthetic_5m_bars() -> None:
    mod = _load_mod()
    rows = []
    px = 100.0
    for i in range(78):
        hh = 9 + (30 + i * 5) // 60
        mm = (30 + i * 5) % 60
        px = px * (1.0 + (0.0012 if i % 3 != 0 else -0.0008))
        rows.append(
            {
                "symbol": "NVDA",
                "datetime": f"2026-12-14 {hh:02d}:{mm:02d}:00",
                "date": "2026-12-14",
                "open": px,
                "high": px * 1.001,
                "low": px * 0.999,
                "close": px * 1.0005,
                "volume": 50000.0,
                "amount": px * 50000.0,
            }
        )
    out = mod.extract_us_hf_daily_factors_from_minute_bars(pd.DataFrame(rows))
    assert len(out) == 1
    assert out.loc[0, "instrument"] == "NVDA"
    assert all(c in out.columns for c in mod.HF16_MICROSTRUCTURE_FACTORS)
    assert all(c in out.columns for c in mod.HF2_SMART_MICROSTRUCTURE_FACTORS)


def test_clean_and_normalize_hf_kaggle_drops_corrupt_and_afterhours() -> None:
    mod = _load_mod()
    raw = pd.DataFrame(
        [
            # Pre-market 08:00 EST -> must be dropped
            {
                "ticker": "nvda",
                "timestamp": "2026-03-02T13:00:00Z",
                "open": 120.0,
                "high": 121.0,
                "low": 119.5,
                "close": 120.5,
                "volume": 1000.0,
            },
            # Regular hours 10:00 EST -> kept
            {
                "ticker": "nvda",
                "timestamp": "2026-03-02T15:00:00Z",
                "open": 121.0,
                "high": 122.0,
                "low": 120.5,
                "close": 121.5,
                "volume": 5000.0,
            },
            # Corrupt high < low -> dropped
            {
                "ticker": "nvda",
                "timestamp": "2026-03-02T15:01:00Z",
                "open": 121.0,
                "high": 119.0,
                "low": 122.0,
                "close": 121.5,
                "volume": 5000.0,
            },
            # Unrelated ticker -> filtered out
            {
                "ticker": "ZZZZ",
                "timestamp": "2026-03-02T15:00:00Z",
                "open": 10.0,
                "high": 11.0,
                "low": 9.0,
                "close": 10.5,
                "volume": 100.0,
            },
        ]
    )
    clean = mod.clean_and_normalize_us_minute_df(raw, allowed_symbols={"NVDA"})
    assert len(clean) == 1
    assert clean.loc[0, "symbol"] == "NVDA"
    assert clean.loc[0, "date"] == "2026-03-02"


def test_back_adjust_split_jumps_removes_10_to_1_fake_crash() -> None:
    mod = _load_mod()
    df = pd.DataFrame(
        [
            {
                "instrument": "NVDA",
                "date": "2024-06-06",
                "open": 1200.0,
                "high": 1220.0,
                "low": 1190.0,
                "close": 1210.0,
            },
            {
                "instrument": "NVDA",
                "date": "2024-06-07",
                "open": 1210.0,
                "high": 1215.0,
                "low": 1200.0,
                "close": 1208.0,
            },
            # 10:1 overnight stock split on 2024-06-10
            {
                "instrument": "NVDA",
                "date": "2024-06-10",
                "open": 120.8,
                "high": 123.0,
                "low": 120.0,
                "close": 122.0,
            },
            {
                "instrument": "NVDA",
                "date": "2024-06-11",
                "open": 122.0,
                "high": 124.0,
                "low": 121.0,
                "close": 123.5,
            },
        ]
    )
    adj = mod._back_adjust_split_jumps(df)
    rets = adj["close"].pct_change().dropna()
    assert float(rets.abs().max()) < 0.05
    assert abs(float(adj.loc[1, "close"]) - 120.8) < 1e-6


def test_alpaca_pipeline_refuses_live_trading(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_mod()
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE_TRADING_ENABLED must remain false"):
        mod.train_walkforward_us_hf_gbdt(pd.DataFrame())
