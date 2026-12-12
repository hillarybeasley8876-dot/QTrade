"""Cryptographically verified loader & dual-source stitcher for QTrade dev bundles.

Handles the cross-device market development bundle (`20261210.rar` / `qtrade-dev.tar`):
- `formal/daily/*.parquet` + `formal/benchmark/sh.510300.parquet` (up to `formal_end`, 2026-11-20)
- `shared/daily/*.parquet` + `shared/benchmark-observation.json` (up to `shared_end`, 2026-12-10)
- `inventory.json` (per-file byte length and SHA-256 pins for all 7,183 files)
- `public/daily_quality.parquet` (verified PAPER close quality receipts)

Follows the bundle contract:
1. Reads `formal` and `shared` separately by product and verifies overlap HFQ continuity
   on common sessions (`rtol=2e-4, atol=1e-3`, matching upstream `audit_tail.py` /
   `prepare_tail.py`).
2. Preserves missing values (`NaN`) without forward-filling missing bars, and exposes
   both explicit price bases (`raw_*` for 100-share execution/accounting and `hfq_*`
   for causal factor/label computation) plus official exchange `limit_up`, `limit_down`,
   and eligibility masks (`score_eligible`, `buy_eligible`, `sell_eligible`, `train_eligible`).
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from qtrade.research.strategy_optimization import assert_simulation_safety

BUNDLE_COLUMNS: tuple[str, ...] = (
    "date",
    "instrument",
    "tradestatus",
    "is_st",
    "candidate",
    "raw_valid",
    "adjustment_valid",
    "score_eligible",
    "buy_eligible",
    "sell_eligible",
    "train_eligible",
    "open",
    "high",
    "low",
    "close",
    "preclose",
    "volume",
    "amount",
    "factor",
    "limit_up",
    "limit_down",
    "hfq_open",
    "hfq_high",
    "hfq_low",
    "hfq_close",
)

BENCHMARK_COLUMNS: tuple[str, ...] = (
    "date",
    "instrument",
    "tradestatus",
    "raw_valid",
    "adjustment_valid",
    "buy_eligible",
    "sell_eligible",
    "open",
    "high",
    "low",
    "close",
    "preclose",
    "volume",
    "amount",
    "factor",
    "limit_up",
    "limit_down",
    "hfq_open",
    "hfq_high",
    "hfq_low",
    "hfq_close",
)

HFQ_COLS: list[str] = ["hfq_open", "hfq_high", "hfq_low", "hfq_close"]
RAW_COLS: list[str] = ["open", "high", "low", "close"]


@dataclass(frozen=True, slots=True)
class BundleVerificationSummary:
    source_path: str
    archive_sha256: str | None
    formal_end: str
    formal_manifest_sha256: str
    shared_end: str
    shared_manifest_sha256: str
    verified_file_count: int
    group_row_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BundleStitchSummary:
    bundle_root: str
    universe_mode: str
    hfq_overlap_policy: str
    formal_end: str
    shared_end: str
    start_date: str
    end_date: str
    symbols_loaded: int
    total_rows: int
    overlap_sessions: list[str]
    extension_sessions: list[str]
    quarantined_hfq_symbols: list[str]
    reanchored_hfq_symbols: list[str]
    last_session: str
    last_session_raw_valid: int
    last_session_adj_valid: int
    last_session_score_eligible: int
    last_session_buy_eligible: int
    benchmark_symbol: str
    benchmark_bridged_sessions: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def canonical_symbol(code: str) -> str:
    """Normalize `sh.600000` / `SH600000` / `sh600000` -> `sh600000`."""
    cleaned = code.strip().replace(".", "").lower()
    if len(cleaned) != 8 or cleaned[:2] not in {"sh", "sz", "bj"}:
        raise ValueError(f"BUNDLE_INVALID_SYMBOL:{code}")
    return cleaned


def to_formal_code(sym: str) -> str:
    c = canonical_symbol(sym)
    return f"{c[:2]}.{c[2:]}"


def to_shared_code(sym: str) -> str:
    return canonical_symbol(sym).upper()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_dev_bundle(
    tar_or_unpacked_path: Path,
    *,
    expected_tar_sha256: str | None = None,
    verify_parquet_metadata: bool = True,
) -> BundleVerificationSummary:
    """Verify `qtrade-dev.tar` or an unpacked `qtrade-data/` directory against `inventory.json`."""
    assert_simulation_safety()
    target = tar_or_unpacked_path.expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"BUNDLE_NOT_FOUND:{target}")

    group_rows: dict[str, int] = {}
    archive_sha: str | None = None

    if target.is_file():
        archive_sha = _sha256_file(target)
        if expected_tar_sha256 is not None and archive_sha != expected_tar_sha256:
            raise ValueError(
                f"BUNDLE_ARCHIVE_SHA256_MISMATCH:expected={expected_tar_sha256},got={archive_sha}"
            )
        with tarfile.open(target, mode="r") as archive:
            inv_member = archive.extractfile("inventory.json")
            if inv_member is None:
                raise ValueError("BUNDLE_INVENTORY_MISSING")
            ledger = json.load(inv_member)
            rows = ledger["files"]
            if len({r["path"] for r in rows}) != len(rows):
                raise ValueError("BUNDLE_DUPLICATE_INVENTORY_PATHS")
            if sorted(archive.getnames()) != sorted(["inventory.json", *(r["path"] for r in rows)]):
                raise ValueError("BUNDLE_ARCHIVE_MEMBER_MISMATCH")
            for r in rows:
                rel = str(r["path"])
                if rel.startswith("/") or ".." in Path(rel).parts:
                    raise ValueError(f"BUNDLE_UNSAFE_PATH:{rel}")
                extracted = archive.extractfile(rel)
                if extracted is None:
                    raise ValueError(f"BUNDLE_MEMBER_UNREADABLE:{rel}")
                body = extracted.read()
                if len(body) != int(r["bytes"]) or hashlib.sha256(body).hexdigest() != r["sha256"]:
                    raise ValueError(f"BUNDLE_FILE_HASH_MISMATCH:{rel}")
                if verify_parquet_metadata and rel.endswith(".parquet"):
                    pf = pq.ParquetFile(io.BytesIO(body))
                    if pf.metadata.num_rows <= 0:
                        raise ValueError(f"BUNDLE_EMPTY_PARQUET:{rel}")
                    grp = rel.rsplit("/", 1)[0]
                    group_rows[grp] = group_rows.get(grp, 0) + int(pf.metadata.num_rows)
    else:
        inv_path = target / "inventory.json"
        if not inv_path.is_file():
            raise FileNotFoundError(f"BUNDLE_INVENTORY_MISSING:{inv_path}")
        ledger = json.loads(inv_path.read_text(encoding="utf-8"))
        rows = ledger["files"]
        for r in rows:
            rel = str(r["path"])
            if rel.startswith("/") or ".." in Path(rel).parts:
                raise ValueError(f"BUNDLE_UNSAFE_PATH:{rel}")
            fpath = target / rel
            if not fpath.is_file():
                raise ValueError(f"BUNDLE_MISSING_UNPACKED_FILE:{rel}")
            if fpath.stat().st_size != int(r["bytes"]) or _sha256_file(fpath) != r["sha256"]:
                raise ValueError(f"BUNDLE_FILE_HASH_MISMATCH:{rel}")
            if verify_parquet_metadata and rel.endswith(".parquet"):
                pf = pq.ParquetFile(fpath)
                if pf.metadata.num_rows <= 0:
                    raise ValueError(f"BUNDLE_EMPTY_PARQUET:{rel}")
                grp = rel.rsplit("/", 1)[0]
                group_rows[grp] = group_rows.get(grp, 0) + int(pf.metadata.num_rows)

    return BundleVerificationSummary(
        source_path=str(target),
        archive_sha256=archive_sha,
        formal_end=str(ledger["formal_end"]),
        formal_manifest_sha256=str(ledger["formal_manifest_sha256"]),
        shared_end=str(ledger["shared_end"]),
        shared_manifest_sha256=str(ledger["shared_manifest_sha256"]),
        verified_file_count=len(rows),
        group_row_counts=group_rows,
    )


def load_daily_quality_receipts(quality_parquet_path: Path) -> pd.DataFrame:
    """Load and validate `public/daily_quality.parquet` close quality statistics."""
    assert_simulation_safety()
    df = pq.read_table(quality_parquet_path.expanduser().resolve()).to_pandas()
    required = {
        "session",
        "stock_raw",
        "stock_adjusted",
        "checked_instruments",
        "source_observed_at",
        "published_at",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"BUNDLE_QUALITY_COLUMNS_MISSING:{sorted(missing)}")
    return df.sort_values("session").reset_index(drop=True)


def _normalize_security_frame(df: pd.DataFrame, sym: str) -> pd.DataFrame:
    """Convert upstream formal/shared Parquet columns to explicit dual-basis research schema."""
    raw_ok = (
        df["raw_valid"].fillna(False).astype(bool)
        & df["tradestatus"].astype(str).eq("1")
        & df["open"].astype(float).gt(0)
        & df["high"].astype(float).gt(0)
        & df["low"].astype(float).gt(0)
        & df["close"].astype(float).gt(0)
    )
    adj_ok = (
        raw_ok
        & df["adjustment_valid"].fillna(False).astype(bool)
        & df["hfq_open"].astype(float).gt(0)
        & df["hfq_high"].astype(float).gt(0)
        & df["hfq_low"].astype(float).gt(0)
        & df["hfq_close"].astype(float).gt(0)
    )

    is_st = (
        df["is_st"].astype(str).eq("1")
        if "is_st" in df.columns
        else pd.Series(False, index=df.index)
    )
    suspended = df["tradestatus"].astype(str).eq("0")
    score_ok = (
        (df["score_eligible"].fillna(False).astype(bool) & adj_ok)
        if "score_eligible" in df.columns
        else adj_ok
    )
    buy_ok = (
        (df["buy_eligible"].fillna(False).astype(bool) & raw_ok & ~is_st & ~suspended)
        if "buy_eligible" in df.columns
        else (raw_ok & ~is_st & ~suspended)
    )
    sell_ok = (
        (df["sell_eligible"].fillna(False).astype(bool) & raw_ok & ~suspended)
        if "sell_eligible" in df.columns
        else (raw_ok & ~suspended)
    )
    # Note: upstream `train_eligible` in formal/daily hardcodes `[OUTSIDE_TRAIN_SEGMENT]`
    # outside its static 2024 window. True walk-forward training eligibility across all
    # years 2017-2026 is `score_ok` paired with finite causal forward open-to-open labels.
    train_ok = score_ok

    out = pd.DataFrame(
        {
            "date": df["date"].astype(str),
            "symbol": sym,
            "raw_open": np.where(raw_ok, df["open"].astype(float), np.nan),
            "raw_high": np.where(raw_ok, df["high"].astype(float), np.nan),
            "raw_low": np.where(raw_ok, df["low"].astype(float), np.nan),
            "raw_close": np.where(raw_ok, df["close"].astype(float), np.nan),
            "preclose": pd.to_numeric(df.get("preclose"), errors="coerce"),
            "hfq_open": np.where(adj_ok, df["hfq_open"].astype(float), np.nan),
            "hfq_high": np.where(adj_ok, df["hfq_high"].astype(float), np.nan),
            "hfq_low": np.where(adj_ok, df["hfq_low"].astype(float), np.nan),
            "hfq_close": np.where(adj_ok, df["hfq_close"].astype(float), np.nan),
            "volume": np.where(raw_ok, pd.to_numeric(df["volume"], errors="coerce"), 0.0),
            "amount": np.where(raw_ok, pd.to_numeric(df["amount"], errors="coerce"), 0.0),
            "factor": pd.to_numeric(df.get("factor"), errors="coerce"),
            "limit_up": pd.to_numeric(df.get("limit_up"), errors="coerce"),
            "limit_down": pd.to_numeric(df.get("limit_down"), errors="coerce"),
            "raw_valid": raw_ok.to_numpy(dtype=bool),
            "adjustment_valid": adj_ok.to_numpy(dtype=bool),
            "is_st": is_st.to_numpy(dtype=bool),
            "suspended": suspended.to_numpy(dtype=bool),
            "score_eligible": score_ok.to_numpy(dtype=bool),
            "buy_eligible": buy_ok.to_numpy(dtype=bool),
            "sell_eligible": sell_ok.to_numpy(dtype=bool),
            "train_eligible": train_ok.to_numpy(dtype=bool),
        }
    )
    return out


def _build_benchmark_frame(
    bundle_root: Path,
    *,
    start_date: str,
    end_date: str,
    target_sessions: list[str],
    etf_510300_bridge_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, int]:
    """Load formal sh.510300 benchmark + shared observation + optional 19-ETF bridge."""
    bm_sym = "sh510300"
    bm_path = bundle_root / "formal" / "benchmark" / "sh.510300.parquet"
    filters = [("date", ">=", start_date), ("date", "<=", end_date)]
    df_fbm = pq.read_table(bm_path, columns=list(BENCHMARK_COLUMNS), filters=filters).to_pandas()
    norm_bm = _normalize_security_frame(df_fbm, bm_sym)
    formal_last_date = str(norm_bm["date"].max()) if not norm_bm.empty else ""
    formal_last_hfq_close = (
        float(norm_bm.loc[norm_bm["date"] == formal_last_date, "hfq_close"].iloc[0])
        if formal_last_date
        else np.nan
    )

    obs_path = bundle_root / "shared" / "benchmark-observation.json"
    obs_rows_by_date: dict[str, dict[str, float]] = {}
    if obs_path.is_file():
        doc = json.loads(obs_path.read_text(encoding="utf-8"))
        hfq_list = doc.get("observations", {}).get("hfq", {}).get("rows") or []
        raw_list = doc.get("observations", {}).get("raw", {}).get("rows") or []
        hfq_rows = {str(r["date"]): r for r in hfq_list}
        raw_rows = {str(r["date"]): r for r in raw_list}
        for d_str in sorted(set(hfq_rows) & set(raw_rows)):
            if start_date <= d_str <= end_date and d_str > formal_last_date:
                hr, rr = hfq_rows[d_str], raw_rows[d_str]
                rc = float(rr["close"])
                hc = float(hr["close"])
                obs_rows_by_date[d_str] = {
                    "raw_open": float(rr["open"]),
                    "raw_high": float(rr["high"]),
                    "raw_low": float(rr["low"]),
                    "raw_close": rc,
                    "preclose": float(rr.get("preclose") or np.nan),
                    "hfq_open": float(hr["open"]),
                    "hfq_high": float(hr["high"]),
                    "hfq_low": float(hr["low"]),
                    "hfq_close": hc,
                    "volume": float(rr["volume"]),
                    "amount": float(rr["amount"]),
                    "factor": hc / rc if rc > 0 else np.nan,
                }

    bridged_count = 0
    extra_records: list[dict[str, Any]] = []
    missing_tail = [
        d for d in target_sessions if d > formal_last_date and start_date <= d <= end_date
    ]

    bridge_by_date: dict[str, pd.Series] = {}
    bridge_scale = 1.0
    if etf_510300_bridge_df is not None and not etf_510300_bridge_df.empty:
        sub = etf_510300_bridge_df[
            etf_510300_bridge_df["symbol"].astype(str).str.lower().str.replace(".", "", regex=False)
            == bm_sym
        ].sort_values("date")
        if not sub.empty:
            bridge_by_date = {str(row["date"]): row for _, row in sub.iterrows()}
            if formal_last_date in bridge_by_date and np.isfinite(formal_last_hfq_close):
                b_anchor = float(bridge_by_date[formal_last_date]["hfq_close"])
                if b_anchor > 0:
                    bridge_scale = formal_last_hfq_close / b_anchor

    for d_str in missing_tail:
        if d_str in obs_rows_by_date:
            vals = obs_rows_by_date[d_str]
        elif d_str in bridge_by_date:
            brow = bridge_by_date[d_str]
            rc = float(brow["raw_close"])
            hc = float(brow["hfq_close"]) * bridge_scale
            vals = {
                "raw_open": float(brow["raw_open"]),
                "raw_high": float(brow["raw_high"]),
                "raw_low": float(brow["raw_low"]),
                "raw_close": rc,
                "preclose": np.nan,
                "hfq_open": float(brow["hfq_open"]) * bridge_scale,
                "hfq_high": float(brow["hfq_high"]) * bridge_scale,
                "hfq_low": float(brow["hfq_low"]) * bridge_scale,
                "hfq_close": hc,
                "volume": float(brow["volume"]),
                "amount": float(brow["amount"]),
                "factor": hc / rc if rc > 0 else np.nan,
            }
            bridged_count += 1
        else:
            continue

        extra_records.append(
            {
                "date": d_str,
                "symbol": bm_sym,
                **vals,
                "limit_up": round(vals["raw_close"] * 1.10, 3),
                "limit_down": round(vals["raw_close"] * 0.90, 3),
                "raw_valid": True,
                "adjustment_valid": True,
                "is_st": False,
                "suspended": False,
                "score_eligible": False,
                "buy_eligible": True,
                "sell_eligible": True,
                "train_eligible": False,
            }
        )

    if extra_records:
        norm_bm = (
            pd.concat([norm_bm, pd.DataFrame(extra_records)], ignore_index=True)
            .drop_duplicates(["date", "symbol"], keep="last")
            .sort_values("date")
            .reset_index(drop=True)
        )
    norm_bm["score_eligible"] = False
    norm_bm["train_eligible"] = False
    return norm_bm, bridged_count


def load_stitched_bundle_panel(
    bundle_root: Path,
    *,
    start_date: str = "2023-01-01",
    end_date: str | None = None,
    universe: Literal["shared_mainboard_2759", "formal_all_4422"] = "shared_mainboard_2759",
    symbols: list[str] | None = None,
    hfq_overlap_policy: Literal["quarantine", "reanchor_overlap"] = "quarantine",
    include_benchmark: bool = True,
    etf_510300_bridge_df: pd.DataFrame | None = None,
    live_extension_df: pd.DataFrame | None = None,
    verify_inventory: bool = False,
) -> tuple[pd.DataFrame, BundleStitchSummary]:
    """Load and stitch `formal/daily` + `shared/daily` with overlap HFQ continuity audit."""
    assert_simulation_safety()
    root = bundle_root.expanduser().resolve()
    inv_path = root / "inventory.json"
    if not inv_path.is_file():
        raise FileNotFoundError(f"BUNDLE_INVENTORY_NOT_FOUND:{inv_path}")
    if verify_inventory:
        verify_dev_bundle(root, verify_parquet_metadata=False)

    inv = json.loads(inv_path.read_text(encoding="utf-8"))
    formal_end = str(inv["formal_end"])
    shared_end = str(inv["shared_end"])
    live_max = (
        str(live_extension_df["date"].max())
        if (live_extension_df is not None and not live_extension_df.empty)
        else ""
    )
    default_end = max(
        shared_end if universe == "shared_mainboard_2759" else formal_end,
        live_max,
    )
    target_end = end_date or default_end

    formal_dir = root / "formal" / "daily"
    shared_dir = root / "shared" / "daily"

    if symbols is not None:
        selected_syms = sorted({canonical_symbol(s) for s in symbols})
    elif universe == "shared_mainboard_2759":
        selected_syms = sorted(canonical_symbol(p.stem) for p in shared_dir.glob("*.parquet"))
    elif universe == "formal_all_4422":
        selected_syms = sorted(canonical_symbol(p.stem) for p in formal_dir.glob("*.parquet"))
    else:
        raise ValueError(f"BUNDLE_UNSUPPORTED_UNIVERSE:{universe}")

    # Load dates from formal slightly before start_date so 2026-11-13..20 overlap is checked
    formal_read_start = min(start_date, "2026-11-13")
    formal_filters = [
        ("date", ">=", formal_read_start),
        ("date", "<=", min(target_end, formal_end)),
    ]

    frames: list[pd.DataFrame] = []
    quarantined: list[str] = []
    reanchored: list[str] = []
    overlap_sessions_set: set[str] = set()
    extension_sessions_set: set[str] = set()

    for sym in selected_syms:
        f_file = formal_dir / f"{to_formal_code(sym)}.parquet"
        s_file = shared_dir / f"{to_shared_code(sym)}.parquet"

        df_f_raw = (
            pq.read_table(f_file, columns=list(BUNDLE_COLUMNS), filters=formal_filters).to_pandas()
            if f_file.is_file() and formal_read_start <= formal_end
            else pd.DataFrame(columns=list(BUNDLE_COLUMNS))
        )

        if s_file.is_file() and target_end > formal_end:
            df_s_all = pq.read_table(
                s_file,
                columns=list(BUNDLE_COLUMNS),
                filters=[("date", "<=", target_end)],
            ).to_pandas()
        else:
            df_s_all = pd.DataFrame(columns=list(BUNDLE_COLUMNS))

        if not df_s_all.empty and not df_f_raw.empty:
            f_ov = df_f_raw[df_f_raw["date"] >= str(df_s_all["date"].min())].set_index("date")
            s_ov = df_s_all[df_s_all["date"] <= formal_end].set_index("date")
            common_days = sorted(set(f_ov.index) & set(s_ov.index))
            overlap_sessions_set.update(common_days)

            ext = df_s_all[df_s_all["date"] > formal_end].copy()
            extension_sessions_set.update(ext["date"].astype(str).tolist())

            if common_days and not ext.empty:
                f_sub = f_ov.loc[common_days]
                s_sub = s_ov.loc[common_days]
                both_adj = (
                    f_sub["adjustment_valid"].fillna(False).astype(bool)
                    & s_sub["adjustment_valid"].fillna(False).astype(bool)
                    & f_sub["hfq_close"].astype(float).gt(0)
                    & s_sub["hfq_close"].astype(float).gt(0)
                )
                if both_adj.any():
                    f_hfq = f_sub.loc[both_adj, HFQ_COLS].to_numpy(dtype=float)
                    s_hfq = s_sub.loc[both_adj, HFQ_COLS].to_numpy(dtype=float)
                    differs = ~np.isclose(f_hfq, s_hfq, rtol=2e-4, atol=1e-3).all(axis=1)
                    if differs.any():
                        if hfq_overlap_policy == "quarantine":
                            ext.loc[:, "adjustment_valid"] = False
                            ext.loc[:, "score_eligible"] = False
                            ext.loc[:, "train_eligible"] = False
                            quarantined.append(sym)
                        else:
                            # Causal overlap factor ratio re-anchoring (only if raw prices match)
                            f_raw = f_sub.loc[both_adj, RAW_COLS].to_numpy(dtype=float)
                            s_raw = s_sub.loc[both_adj, RAW_COLS].to_numpy(dtype=float)
                            if np.isclose(f_raw, s_raw, rtol=0.0, atol=1e-4).all():
                                scale = float(np.median(f_hfq[:, 3] / s_hfq[:, 3]))
                                for hcol in HFQ_COLS:
                                    ext.loc[:, hcol] = ext[hcol].astype(float) * scale
                                reanchored.append(sym)
                            else:
                                ext.loc[:, "adjustment_valid"] = False
                                ext.loc[:, "score_eligible"] = False
                                ext.loc[:, "train_eligible"] = False
                                quarantined.append(sym)

            combined_raw = pd.concat(
                [df_f_raw[df_f_raw["date"] >= start_date], ext[ext["date"] >= start_date]],
                ignore_index=True,
            )
        elif not df_f_raw.empty:
            combined_raw = df_f_raw[df_f_raw["date"] >= start_date].copy()
        elif not df_s_all.empty:
            combined_raw = df_s_all[df_s_all["date"] >= start_date].copy()
        else:
            continue

        if combined_raw.empty:
            continue
        frames.append(_normalize_security_frame(combined_raw, sym))

    if not frames:
        raise ValueError("BUNDLE_NO_ROWS_IN_RANGE")

    stock_panel = pd.concat(frames, ignore_index=True)
    if (
        live_extension_df is not None
        and not live_extension_df.empty
        and target_end > shared_end
    ):
        ext_live = live_extension_df[
            (live_extension_df["date"].astype(str) > shared_end)
            & (live_extension_df["date"].astype(str) <= target_end)
            & (live_extension_df["date"].astype(str) >= start_date)
            & (live_extension_df["symbol"].astype(str).isin(selected_syms))
        ].copy()
        if not ext_live.empty:
            for col in stock_panel.columns:
                if col not in ext_live.columns:
                    ext_live[col] = np.nan
            ext_live = ext_live[list(stock_panel.columns)]
            extension_sessions_set.update(ext_live["date"].astype(str).unique().tolist())
            stock_panel = (
                pd.concat([stock_panel, ext_live], ignore_index=True)
                .drop_duplicates(["date", "symbol"], keep="last")
                .reset_index(drop=True)
            )
    all_dates = sorted(stock_panel["date"].unique().tolist())
    last_day = all_dates[-1]
    last_slice = stock_panel[stock_panel["date"] == last_day]

    raw_valid_cnt = int(last_slice["raw_valid"].sum())
    adj_valid_cnt = int(last_slice["adjustment_valid"].sum())
    score_ok_cnt = int(last_slice["score_eligible"].sum())
    buy_ok_cnt = int(last_slice["buy_eligible"].sum())

    bridged_bm = 0
    if include_benchmark:
        bm_df, bridged_bm = _build_benchmark_frame(
            root,
            start_date=start_date,
            end_date=target_end,
            target_sessions=all_dates,
            etf_510300_bridge_df=etf_510300_bridge_df,
        )
        full_panel = pd.concat([stock_panel, bm_df], ignore_index=True)
    else:
        full_panel = stock_panel

    full_panel = full_panel.sort_values(["date", "symbol"]).reset_index(drop=True)
    summary = BundleStitchSummary(
        bundle_root=str(root),
        universe_mode=universe,
        hfq_overlap_policy=hfq_overlap_policy,
        formal_end=formal_end,
        shared_end=shared_end,
        start_date=all_dates[0],
        end_date=last_day,
        symbols_loaded=len(selected_syms),
        total_rows=int(len(full_panel)),
        overlap_sessions=sorted(overlap_sessions_set),
        extension_sessions=sorted(extension_sessions_set),
        quarantined_hfq_symbols=sorted(quarantined),
        reanchored_hfq_symbols=sorted(reanchored),
        last_session=last_day,
        last_session_raw_valid=raw_valid_cnt,
        last_session_adj_valid=adj_valid_cnt,
        last_session_score_eligible=score_ok_cnt,
        last_session_buy_eligible=buy_ok_cnt,
        benchmark_symbol="sh510300",
        benchmark_bridged_sessions=bridged_bm,
    )
    return full_panel, summary
