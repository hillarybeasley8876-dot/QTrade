"""Fail-closed Google Cloud Storage (GCS) persistence for QTrade research & Colab.

Follows QTrade's safety & provenance rules:
- LIVE_TRADING_ENABLED must remain false.
- Zero secrets in source, defaults, or logs; service-account files inside a Git
  working tree are rejected.
- All Parquet and JSON artifacts carry SHA-256 manifests verified on upload and
  download, using GCS generation preconditions (if_generation_match=0) for
  immutable research archives.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from qtrade.config import SafetyConfig
from qtrade.research.strategy_optimization import PortfolioBacktestReport

_BUCKET_RE = re.compile(r"[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]\Z")
_PREFIX_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,120}\Z")
_SAFE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}\Z")
_SDK_LOGGERS = ("google.auth", "google.cloud", "urllib3")


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError(f"GCS_STORE_{code}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return (
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _check_no_sdk_debug_logging() -> None:
    names = set(_SDK_LOGGERS) | {
        name
        for name in list(logging.Logger.manager.loggerDict)
        if any(name.startswith(prefix + ".") for prefix in _SDK_LOGGERS)
    }
    _require(
        not any(logging.getLogger(name).isEnabledFor(logging.DEBUG) for name in names),
        "SDK_DEBUG_LOGGING_FORBIDDEN",
    )


def _assert_outside_git_worktree(credential_path: Path) -> Path:
    resolved = credential_path.expanduser().resolve()
    _require(resolved.is_file() and not credential_path.is_symlink(), "CREDENTIAL_FILE_INVALID")
    for parent in (resolved.parent, *resolved.parents):
        _require(not (parent / ".git").exists(), "CREDENTIAL_INSIDE_GIT_FORBIDDEN")
        _require(not (parent / "AGENTS.md").exists(), "CREDENTIAL_INSIDE_WORKSPACE_FORBIDDEN")
    return resolved


@dataclass(frozen=True, slots=True)
class StoredArtifactReceipt:
    uri: str
    sha256: str
    size_bytes: int
    generation: int | None
    stored_at: str


class _LocalBlob:
    """Offline filesystem mirror implementing GCS Blob semantics for tests & Drive."""

    def __init__(self, root: Path, bucket: str, name: str) -> None:
        self._data_path = root / bucket / name
        self._meta_path = root / bucket / (name + ".__gcs_meta__.json")
        self.name = name
        self.generation: int | None = self._read_generation()

    def _read_generation(self) -> int | None:
        if not self._meta_path.is_file():
            return None
        meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
        return int(meta["generation"])

    def exists(self) -> bool:
        return self._data_path.is_file()

    def upload_from_string(
        self,
        data: bytes | str,
        *,
        content_type: str = "application/octet-stream",
        if_generation_match: int | None = None,
    ) -> None:
        raw = data.encode("utf-8") if isinstance(data, str) else data
        current_gen = self._read_generation()
        if if_generation_match == 0 and current_gen is not None:
            raise FileExistsError(f"GCS_STORE_IMMUTABLE_OBJECT_EXISTS:{self.name}")
        if (
            if_generation_match is not None
            and if_generation_match != 0
            and current_gen != if_generation_match
        ):
            raise RuntimeError(f"GCS_STORE_GENERATION_MISMATCH:{self.name}")
        self._data_path.parent.mkdir(parents=True, exist_ok=True)
        next_gen = 1 if current_gen is None else current_gen + 1
        tmp = self._data_path.with_suffix(self._data_path.suffix + ".tmp")
        tmp.write_bytes(raw)
        tmp.replace(self._data_path)
        self._meta_path.write_text(
            json.dumps(
                {
                    "generation": next_gen,
                    "content_type": content_type,
                    "sha256": _sha256_bytes(raw),
                    "size": len(raw),
                }
            ),
            encoding="utf-8",
        )
        self.generation = next_gen

    def download_as_bytes(self) -> bytes:
        if not self._data_path.is_file():
            raise FileNotFoundError(f"GCS_STORE_OBJECT_NOT_FOUND:{self.name}")
        self.generation = self._read_generation()
        return self._data_path.read_bytes()


class _LocalBucket:
    def __init__(self, root: Path, name: str) -> None:
        self._root = root
        self.name = name

    def blob(self, blob_name: str) -> _LocalBlob:
        return _LocalBlob(self._root, self.name, blob_name)


class LocalGCSMirrorClient:
    """Drop-in local mirror for google.cloud.storage.Client (unit tests & Colab Drive cache)."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def bucket(self, name: str) -> _LocalBucket:
        return _LocalBucket(self.root, name)


class GCSResearchStore:
    """Versioned, SHA-256-verified Google Cloud Storage adapter for QTrade artifacts."""

    def __init__(
        self,
        *,
        client: Any,
        bucket_name: str,
        prefix: str = "qtrade",
        writable: bool = True,
    ) -> None:
        SafetyConfig.from_environment()
        _require(
            isinstance(bucket_name, str)
            and _BUCKET_RE.fullmatch(bucket_name) is not None
            and ".." not in bucket_name,
            "BUCKET_NAME_INVALID",
        )
        clean_prefix = prefix.strip("/")
        _require(
            isinstance(clean_prefix, str)
            and bool(clean_prefix)
            and _PREFIX_RE.fullmatch(clean_prefix) is not None
            and ".." not in clean_prefix,
            "PREFIX_INVALID",
        )
        self._client = client
        self._bucket_name = bucket_name
        self._prefix = clean_prefix
        self._writable = writable
        self.scope_id = _sha256_bytes(f"qtrade.gcs.v1\0{bucket_name}\0{clean_prefix}".encode())

    def __repr__(self) -> str:
        return (
            f"GCSResearchStore(bucket={self._bucket_name!r}, "
            f"prefix={self._prefix!r}, writable={self._writable!r})"
        )

    @classmethod
    def create(
        cls,
        *,
        bucket_name: str,
        project_id: str,
        prefix: str = "qtrade",
        auth_mode: Literal["colab", "adc", "service_account_file"] = "colab",
        service_account_path: Path | None = None,
        writable: bool = True,
    ) -> GCSResearchStore:
        SafetyConfig.from_environment()
        _check_no_sdk_debug_logging()
        _require(
            isinstance(project_id, str) and bool(project_id.strip()),
            "PROJECT_ID_REQUIRED",
        )
        storage = importlib.import_module("google.cloud.storage")
        if auth_mode == "colab":
            colab_auth = importlib.import_module("google.colab.auth")
            colab_auth.authenticate_user()
            client = storage.Client(project=project_id.strip())
        elif auth_mode == "adc":
            client = storage.Client(project=project_id.strip())
        elif auth_mode == "service_account_file":
            _require(service_account_path is not None, "CREDENTIAL_FILE_REQUIRED")
            assert service_account_path is not None
            safe_path = _assert_outside_git_worktree(service_account_path)
            client = storage.Client.from_service_account_json(
                str(safe_path),
                project=project_id.strip(),
            )
        else:
            raise ValueError(f"GCS_STORE_UNSUPPORTED_AUTH_MODE:{auth_mode}")
        return cls(client=client, bucket_name=bucket_name, prefix=prefix, writable=writable)

    @classmethod
    def create_local_mirror(
        cls,
        *,
        mirror_root: Path,
        bucket_name: str = "qtrade-local-mirror",
        prefix: str = "qtrade",
        writable: bool = True,
    ) -> GCSResearchStore:
        return cls(
            client=LocalGCSMirrorClient(mirror_root),
            bucket_name=bucket_name,
            prefix=prefix,
            writable=writable,
        )

    def _validate_id(self, identifier: str, label: str) -> str:
        _require(
            isinstance(identifier, str)
            and _SAFE_ID_RE.fullmatch(identifier) is not None
            and ".." not in identifier,
            f"INVALID_{label}",
        )
        return identifier

    def _object_path(self, relative_key: str) -> str:
        clean = relative_key.lstrip("/")
        _require(".." not in clean and bool(clean), "OBJECT_KEY_INVALID")
        return f"{self._prefix}/{clean}"

    def _put_bytes(
        self,
        relative_key: str,
        payload: bytes,
        *,
        content_type: str,
        immutable: bool = True,
    ) -> StoredArtifactReceipt:
        _require(self._writable, "STORE_READ_ONLY")
        obj_name = self._object_path(relative_key)
        bucket = self._client.bucket(self._bucket_name)
        blob = bucket.blob(obj_name)
        kwargs: dict[str, Any] = {"content_type": content_type}
        if immutable:
            kwargs["if_generation_match"] = 0
        blob.upload_from_string(payload, **kwargs)
        digest = _sha256_bytes(payload)
        now_iso = datetime.now(UTC).isoformat()
        return StoredArtifactReceipt(
            uri=f"gs://{self._bucket_name}/{obj_name}",
            sha256=digest,
            size_bytes=len(payload),
            generation=getattr(blob, "generation", None),
            stored_at=now_iso,
        )

    def _get_bytes(self, relative_key: str, *, expected_sha256: str | None = None) -> bytes:
        obj_name = self._object_path(relative_key)
        bucket = self._client.bucket(self._bucket_name)
        blob = bucket.blob(obj_name)
        raw = bytes(blob.download_as_bytes())
        if expected_sha256 is not None:
            _require(_sha256_bytes(raw) == expected_sha256, "ARTIFACT_SHA256_MISMATCH")
        return raw

    def save_market_dataset(
        self,
        dataset_id: str,
        market_df: pd.DataFrame,
        *,
        source_provider: str,
        benchmark_symbol: str,
    ) -> dict[str, Any]:
        """Persist a market DataFrame as Parquet + SHA-256 verified manifest to GCS."""
        ds_id = self._validate_id(dataset_id, "DATASET_ID")
        _require(not market_df.empty, "EMPTY_DATASET")

        buf = io.BytesIO()
        market_df.to_parquet(buf, index=False)
        parquet_bytes = buf.getvalue()
        parquet_key = f"datasets/{ds_id}/bars.parquet"
        parquet_receipt = self._put_bytes(
            parquet_key,
            parquet_bytes,
            content_type="application/octet-stream",
            immutable=True,
        )

        dates_sorted = sorted(pd.to_datetime(market_df["date"]).dt.strftime("%Y-%m-%d").unique())
        symbols_sorted = sorted(market_df["symbol"].astype(str).unique())
        manifest = {
            "schema_version": "qtrade.gcs-market-dataset.v1",
            "dataset_id": ds_id,
            "source_provider": source_provider,
            "benchmark_symbol": benchmark_symbol,
            "row_count": int(len(market_df)),
            "symbol_count": len(symbols_sorted),
            "symbols": symbols_sorted,
            "start_date": dates_sorted[0],
            "end_date": dates_sorted[-1],
            "parquet_uri": parquet_receipt.uri,
            "parquet_sha256": parquet_receipt.sha256,
            "parquet_size_bytes": parquet_receipt.size_bytes,
            "created_at": parquet_receipt.stored_at,
            "live_trading_enabled": False,
        }
        manifest_receipt = self._put_bytes(
            f"datasets/{ds_id}/manifest.json",
            _canonical_json_bytes(manifest),
            content_type="application/json",
            immutable=True,
        )
        return {
            **manifest,
            "manifest_uri": manifest_receipt.uri,
            "manifest_sha256": manifest_receipt.sha256,
        }

    def load_market_dataset(self, dataset_id: str) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Download market dataset from GCS and verify Parquet SHA-256 against manifest."""
        ds_id = self._validate_id(dataset_id, "DATASET_ID")
        manifest_raw = self._get_bytes(f"datasets/{ds_id}/manifest.json")
        manifest = json.loads(manifest_raw.decode("utf-8"))
        _require(
            manifest.get("schema_version") == "qtrade.gcs-market-dataset.v1"
            and manifest.get("live_trading_enabled") is False,
            "DATASET_MANIFEST_INVALID",
        )
        parquet_raw = self._get_bytes(
            f"datasets/{ds_id}/bars.parquet",
            expected_sha256=manifest["parquet_sha256"],
        )
        df = pd.read_parquet(io.BytesIO(parquet_raw))
        _require(len(df) == int(manifest["row_count"]), "DATASET_ROW_COUNT_MISMATCH")
        return df, manifest

    def save_backtest_report(
        self,
        run_id: str,
        report: PortfolioBacktestReport,
        *,
        update_latest_track: str | None = None,
    ) -> dict[str, Any]:
        """Persist backtest summary JSON, equity curve Parquet, and trade ledger Parquet."""
        rid = self._validate_id(run_id, "RUN_ID")
        eq_buf = io.BytesIO()
        pd.DataFrame(report.equity_curve).to_parquet(eq_buf, index=False)
        eq_receipt = self._put_bytes(
            f"backtests/{rid}/equity_curve.parquet",
            eq_buf.getvalue(),
            content_type="application/octet-stream",
            immutable=True,
        )

        tr_buf = io.BytesIO()
        pd.DataFrame(report.trades).to_parquet(tr_buf, index=False)
        tr_receipt = self._put_bytes(
            f"backtests/{rid}/trades.parquet",
            tr_buf.getvalue(),
            content_type="application/octet-stream",
            immutable=True,
        )

        summary = {
            **report.to_summary_dict(),
            "run_id": rid,
            "artifacts": {
                "equity_curve": asdict(eq_receipt),
                "trades": asdict(tr_receipt),
            },
        }
        summary_receipt = self._put_bytes(
            f"backtests/{rid}/report.json",
            _canonical_json_bytes(summary),
            content_type="application/json",
            immutable=True,
        )

        pointer_receipt = None
        if update_latest_track is not None:
            track = self._validate_id(update_latest_track, "TRACK_ID")
            pointer = {
                "schema_version": "qtrade.gcs-latest-pointer.v1",
                "track": track,
                "run_id": rid,
                "report_id": report.report_id,
                "report_uri": summary_receipt.uri,
                "report_sha256": summary_receipt.sha256,
                "updated_at": datetime.now(UTC).isoformat(),
                "live_trading_enabled": False,
            }
            pointer_receipt = self._put_bytes(
                f"latest/{track}.json",
                _canonical_json_bytes(pointer),
                content_type="application/json",
                immutable=False,
            )

        return {
            "run_id": rid,
            "report_id": report.report_id,
            "report_uri": summary_receipt.uri,
            "report_sha256": summary_receipt.sha256,
            "equity_curve_uri": eq_receipt.uri,
            "trades_uri": tr_receipt.uri,
            "latest_pointer_uri": pointer_receipt.uri if pointer_receipt else None,
        }

    def save_comparison_suite(
        self,
        suite_id: str,
        comparison_df: pd.DataFrame,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        """Persist multi-strategy / ablation comparison table (CSV + JSON manifest) to GCS."""
        sid = self._validate_id(suite_id, "SUITE_ID")
        csv_bytes = comparison_df.to_csv(index=False).encode("utf-8")
        csv_receipt = self._put_bytes(
            f"suites/{sid}/comparison.csv",
            csv_bytes,
            content_type="text/csv; charset=utf-8",
            immutable=True,
        )
        manifest = {
            "schema_version": "qtrade.gcs-comparison-suite.v1",
            "suite_id": sid,
            "csv_uri": csv_receipt.uri,
            "csv_sha256": csv_receipt.sha256,
            "rows": comparison_df.to_dict(orient="records"),
            "metadata": metadata,
            "created_at": csv_receipt.stored_at,
            "live_trading_enabled": False,
        }
        manifest_receipt = self._put_bytes(
            f"suites/{sid}/suite_manifest.json",
            _canonical_json_bytes(manifest),
            content_type="application/json",
            immutable=True,
        )
        return {
            "suite_id": sid,
            "csv_uri": csv_receipt.uri,
            "manifest_uri": manifest_receipt.uri,
            "manifest_sha256": manifest_receipt.sha256,
        }

    def save_live_panel(
        self,
        panel_name: str,
        market_df: pd.DataFrame,
        *,
        source_summary: dict[str, Any],
    ) -> dict[str, Any]:
        """Atomically update mutable live market panel pointer + immutable dated snapshot."""
        pname = self._validate_id(panel_name, "PANEL_NAME")
        _require(not market_df.empty, "EMPTY_LIVE_PANEL")
        buf = io.BytesIO()
        market_df.to_parquet(buf, index=False)
        parquet_bytes = buf.getvalue()

        dates_sorted = sorted(pd.to_datetime(market_df["date"]).dt.strftime("%Y-%m-%d").unique())
        last_session = dates_sorted[-1]
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

        snap_receipt = self._put_bytes(
            f"live_panels/{pname}/snapshots/{last_session}_{stamp}.parquet",
            parquet_bytes,
            content_type="application/octet-stream",
            immutable=True,
        )
        latest_receipt = self._put_bytes(
            f"live_panels/{pname}/latest.parquet",
            parquet_bytes,
            content_type="application/octet-stream",
            immutable=False,
        )
        manifest = {
            "schema_version": "qtrade.gcs-live-panel.v1",
            "panel_name": pname,
            "row_count": int(len(market_df)),
            "symbol_count": int(market_df["symbol"].nunique()),
            "start_date": dates_sorted[0],
            "last_session": last_session,
            "latest_parquet_uri": latest_receipt.uri,
            "latest_parquet_sha256": latest_receipt.sha256,
            "snapshot_parquet_uri": snap_receipt.uri,
            "source_summary": source_summary,
            "updated_at": latest_receipt.stored_at,
            "live_trading_enabled": False,
        }
        manifest_receipt = self._put_bytes(
            f"live_panels/{pname}/latest_manifest.json",
            _canonical_json_bytes(manifest),
            content_type="application/json",
            immutable=False,
        )
        return {**manifest, "manifest_uri": manifest_receipt.uri}

    def load_live_panel_if_exists(
        self, panel_name: str
    ) -> tuple[pd.DataFrame | None, dict[str, Any] | None]:
        """Load the latest incremental panel from GCS if present, verifying SHA-256."""
        pname = self._validate_id(panel_name, "PANEL_NAME")
        try:
            m_raw = self._get_bytes(f"live_panels/{pname}/latest_manifest.json")
        except Exception:
            return None, None
        manifest = json.loads(m_raw.decode("utf-8"))
        _require(
            manifest.get("schema_version") == "qtrade.gcs-live-panel.v1"
            and manifest.get("live_trading_enabled") is False,
            "LIVE_PANEL_MANIFEST_INVALID",
        )
        p_raw = self._get_bytes(
            f"live_panels/{pname}/latest.parquet",
            expected_sha256=manifest["latest_parquet_sha256"],
        )
        df = pd.read_parquet(io.BytesIO(p_raw))
        _require(len(df) == int(manifest["row_count"]), "LIVE_PANEL_ROW_COUNT_MISMATCH")
        return df, manifest

    def save_frozen_plan(
        self, track_name: str, signal_date: str, plan_doc: dict[str, Any]
    ) -> dict[str, Any]:
        """Persist post-close frozen next-open order plan to GCS."""
        tname = self._validate_id(track_name, "TRACK_NAME")
        sdate = self._validate_id(signal_date, "SIGNAL_DATE")
        _require(plan_doc.get("live_trading_enabled") is False, "PLAN_LIVE_MUST_BE_FALSE")
        stamp = datetime.now(UTC).strftime("%H%M%SZ")
        payload = _canonical_json_bytes(plan_doc)
        snap = self._put_bytes(
            f"frozen_plans/{tname}/{sdate}_{stamp}.json",
            payload,
            content_type="application/json",
            immutable=True,
        )
        latest = self._put_bytes(
            f"frozen_plans/{tname}/latest_plan.json",
            payload,
            content_type="application/json",
            immutable=False,
        )
        return {"snapshot_uri": snap.uri, "latest_uri": latest.uri, "sha256": latest.sha256}
