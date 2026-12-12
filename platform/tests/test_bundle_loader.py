"""Tests for `qtrade.research.bundle_loader` and bundle-seeded incremental updates."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from qtrade.research.bundle_loader import (
    canonical_symbol,
    load_daily_quality_receipts,
    load_stitched_bundle_panel,
    verify_dev_bundle,
)
from qtrade.research.daily_market_updater import sync_bundle_mainboard_to_store
from qtrade.research.gcs_object_store import GCSResearchStore


def _make_bar_df(
    dates: list[str],
    code: str,
    base_raw: float,
    hfq_factor: float,
    *,
    is_st: str = "0",
    score_eligible: bool = True,
) -> pd.DataFrame:
    rows = []
    for i, d in enumerate(dates):
        rc = round(base_raw * (1.0 + 0.005 * i), 2)
        ro = round(rc * 0.995, 2)
        rh = round(rc * 1.01, 2)
        rl = round(rc * 0.99, 2)
        pre = round(base_raw * (1.0 + 0.005 * max(0, i - 1)), 2)
        rows.append(
            {
                "date": d,
                "instrument": code,
                "tradestatus": "1",
                "is_st": is_st,
                "candidate": True,
                "raw_valid": True,
                "adjustment_valid": True,
                "score_eligible": score_eligible,
                "buy_eligible": is_st == "0",
                "sell_eligible": True,
                "train_eligible": score_eligible,
                "open": ro,
                "high": rh,
                "low": rl,
                "close": rc,
                "preclose": pre,
                "volume": 1_000_000.0,
                "amount": 1_000_000.0 * rc,
                "factor": hfq_factor,
                "limit_up": round(pre * 1.10, 2),
                "limit_down": round(pre * 0.90, 2),
                "hfq_open": round(ro * hfq_factor, 6),
                "hfq_high": round(rh * hfq_factor, 6),
                "hfq_low": round(rl * hfq_factor, 6),
                "hfq_close": round(rc * hfq_factor, 6),
            }
        )
    return pd.DataFrame(rows)


def _parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), buf)
    return buf.getvalue()


def _create_synthetic_bundle(tmp_path: Path) -> tuple[Path, Path, str]:
    formal_dates = ["2026-11-18", "2026-11-19", "2026-11-20"]
    shared_dates = ["2026-11-19", "2026-11-20", "2026-11-23", "2026-12-10"]

    # Symbol 1: clean HFQ overlap continuity
    f_600000 = _make_bar_df(formal_dates, "sh.600000", 10.0, 12.0)
    s_600000 = _make_bar_df(shared_dates, "sh.600000", 10.05, 12.0)
    # Match exact overlap raw & hfq on 11-19 and 11-20
    s_600000.iloc[:2] = f_600000.iloc[1:].to_numpy()

    # Symbol 2: overlap HFQ drift (e.g. different anchor factor between formal and shared)
    f_000001 = _make_bar_df(formal_dates, "sz.000001", 15.0, 100.0)
    s_000001 = _make_bar_df(shared_dates, "sz.000001", 15.0, 105.0)
    for col in ("open", "high", "low", "close", "preclose"):
        s_000001.loc[s_000001["date"].isin(["2026-11-19", "2026-11-20"]), col] = (
            f_000001.loc[f_000001["date"].isin(["2026-11-19", "2026-11-20"]), col].to_numpy()
        )

    bm_df = _make_bar_df(formal_dates, "sh.510300", 4.0, 1.25).drop(
        columns=["is_st", "candidate", "score_eligible", "train_eligible"]
    )
    bm_obs = {
        "instrument": "sh.510300",
        "observations": {
            "hfq": {
                "rows": [
                    {
                        "date": "2026-12-10",
                        "open": "5.160",
                        "high": "5.240",
                        "low": "5.150",
                        "close": "5.186",
                    }
                ]
            },
            "raw": {
                "rows": [
                    {
                        "date": "2026-12-10",
                        "open": "4.076",
                        "high": "4.135",
                        "low": "4.069",
                        "close": "4.093",
                        "preclose": "4.069",
                        "volume": "830036268",
                        "amount": "3404481007",
                    }
                ]
            },
        },
    }

    members: dict[str, bytes] = {
        "formal/daily/sh.600000.parquet": _parquet_bytes(f_600000),
        "formal/daily/sz.000001.parquet": _parquet_bytes(f_000001),
        "formal/benchmark/sh.510300.parquet": _parquet_bytes(bm_df),
        "shared/daily/SH600000.parquet": _parquet_bytes(s_600000),
        "shared/daily/SZ000001.parquet": _parquet_bytes(s_000001),
        "shared/benchmark-observation.json": json.dumps(bm_obs).encode("utf-8"),
    }
    inv_files = [
        {
            "path": name,
            "sha256": hashlib.sha256(body).hexdigest(),
            "bytes": len(body),
        }
        for name, body in sorted(members.items())
    ]
    inventory = {
        "formal_end": "2026-11-20",
        "formal_manifest_sha256": "a" * 64,
        "shared_end": "2026-12-10",
        "shared_manifest_sha256": "b" * 64,
        "files": inv_files,
    }
    inv_bytes = json.dumps(inventory).encode("utf-8")

    tar_path = tmp_path / "qtrade-dev.tar"
    unpacked_dir = tmp_path / "qtrade-data"
    with tarfile.open(tar_path, mode="w") as tar:
        for name, body in [*sorted(members.items()), ("inventory.json", inv_bytes)]:
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
            dest = unpacked_dir / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(body)

    tar_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    return tar_path, unpacked_dir, tar_sha


def test_canonical_symbol_normalization() -> None:
    assert canonical_symbol("sh.600000") == "sh600000"
    assert canonical_symbol("SZ000001") == "sz000001"
    with pytest.raises(ValueError, match="BUNDLE_INVALID_SYMBOL"):
        canonical_symbol("AAPL")


def test_verify_dev_bundle_archive_and_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    tar_path, unpacked_dir, tar_sha = _create_synthetic_bundle(tmp_path)

    res_tar = verify_dev_bundle(tar_path, expected_tar_sha256=tar_sha)
    assert res_tar.verified_file_count == 6
    assert res_tar.formal_end == "2026-11-20"
    assert res_tar.shared_end == "2026-12-10"
    assert res_tar.group_row_counts["formal/daily"] == 6
    assert res_tar.group_row_counts["shared/daily"] == 8

    res_dir = verify_dev_bundle(unpacked_dir)
    assert res_dir.verified_file_count == 6

    with pytest.raises(ValueError, match="BUNDLE_ARCHIVE_SHA256_MISMATCH"):
        verify_dev_bundle(tar_path, expected_tar_sha256="0" * 64)


def test_stitch_quarantines_or_reanchors_hfq_overlap_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    _, unpacked_dir, _ = _create_synthetic_bundle(tmp_path)

    panel_q, sum_q = load_stitched_bundle_panel(
        unpacked_dir,
        start_date="2026-11-18",
        hfq_overlap_policy="quarantine",
    )
    assert sum_q.quarantined_hfq_symbols == ["sz000001"]
    ext_000001 = panel_q[(panel_q["symbol"] == "sz000001") & (panel_q["date"] == "2026-12-10")]
    assert len(ext_000001) == 1
    # Raw execution quote preserved while HFQ & score_eligible are quarantined
    assert bool(ext_000001["raw_valid"].iloc[0]) is True
    assert np.isfinite(float(ext_000001["raw_close"].iloc[0]))
    assert bool(ext_000001["adjustment_valid"].iloc[0]) is False
    assert bool(ext_000001["score_eligible"].iloc[0]) is False
    assert np.isnan(float(ext_000001["hfq_close"].iloc[0]))

    panel_r, sum_r = load_stitched_bundle_panel(
        unpacked_dir,
        start_date="2026-11-18",
        hfq_overlap_policy="reanchor_overlap",
    )
    assert sum_r.reanchored_hfq_symbols == ["sz000001"]
    ext_r = panel_r[(panel_r["symbol"] == "sz000001") & (panel_r["date"] == "2026-12-10")]
    assert bool(ext_r["adjustment_valid"].iloc[0]) is True
    assert np.isfinite(float(ext_r["hfq_close"].iloc[0]))


def test_load_daily_quality_and_bundle_incremental_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    _, unpacked_dir, _ = _create_synthetic_bundle(tmp_path)

    q_df = pd.DataFrame(
        [
            {
                "session": "2026-12-10",
                "stock_raw": 2602,
                "stock_adjusted": 2559,
                "checked_instruments": 2760,
                "source_observed_at": "2026-12-10T11:31:44+00:00",
                "published_at": "2026-12-10T11:37:52+00:00",
            }
        ]
    )
    q_path = tmp_path / "daily_quality.parquet"
    pq.write_table(pa.Table.from_pandas(q_df, preserve_index=False), q_path)
    loaded_q = load_daily_quality_receipts(q_path)
    assert int(loaded_q["stock_raw"].iloc[0]) == 2602

    # Mock incremental Tencent + Sina rights for 2026-12-11
    import qtrade.research.daily_market_updater as upd

    monkeypatch.setattr(upd, "fetch_sina_cash_and_split_rights", lambda sym: [])

    def _fake_qq(sym: str, start_date: str, end_date: str, max_bars: int = 80) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "date": "2026-12-11",
                    "symbol": sym,
                    "raw_open": 10.20,
                    "raw_high": 10.40,
                    "raw_low": 10.10,
                    "raw_close": 10.35,
                    "volume": 500_000.0,
                    "amount": 5_175_000.0,
                }
            ]
        )

    monkeypatch.setattr(upd, "fetch_tencent_raw_daily", _fake_qq)

    store = GCSResearchStore.create_local_mirror(mirror_root=tmp_path / "mirror")
    synced_df, receipt = sync_bundle_mainboard_to_store(
        bundle_root=unpacked_dir,
        store=store,
        start_date="2026-11-18",
        target_end="2026-12-11",
        max_workers=2,
    )
    assert receipt["last_session"] == "2026-12-11"
    assert "2026-12-11" in set(synced_df["date"])
    row_600000 = synced_df[
        (synced_df["symbol"] == "sh600000") & (synced_df["date"] == "2026-12-11")
    ]
    assert bool(row_600000["score_eligible"].iloc[0]) is True
    assert np.isfinite(float(row_600000["hfq_close"].iloc[0]))
