"""Finite incremental daily ticks for the independent P3 research account.

Reuse audit: the existing BaoStock capture/session lease retains original
RAW/HFQ observations. dynamic_pool.build_daily owns qualification and masks.
The existing native9 expression functions and frozen Ridge adapter own
inference. personal_p3_paper owns all account execution and persistence.
"""

from __future__ import annotations

import json
import os
import re
import socket
from datetime import UTC, datetime
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from uuid import uuid4

from qtrade.research import dynamic_pool as pool
from qtrade.research.personal.contract import mainboard_code
from qtrade.research.personal.fees import require
from qtrade.research.personal_forward_signals import (
    archive_forward,
    calendar_sessions,
    session_time,
)
from qtrade.research.personal_p3_paper import account_config, freeze_intent, settle_request, status
from qtrade.research.personal_source_observations import publish_once


def clock_now():
    return datetime.now(UTC)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".pending-" + uuid4().hex + ".json")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _pin(path):
    path = Path(path)
    return {"bytes": path.stat().st_size, "sha256": sha256(path.read_bytes()).hexdigest()}


def _safe_error(error):
    value = str(error)
    return value if re.fullmatch(r"[A-Z0-9_]+", value) else type(error).__name__


def last_closed(sessions, now):
    local = now.astimezone(session_time(sessions[0], 16, 30).tzinfo)
    eligible = [day for day in sessions if session_time(day, 16, 30) <= local]
    return eligible[-1] if eligible else None


def load_config(path):
    value = _read(path)
    require(value["schema_version"] == "qtrade.personal-p3-daily-config.v1", "P3_DAILY_CONFIG")
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_FALSE")
    base = Path(value["base_source_root"])
    runtime = Path(value["runtime_root"]).resolve()
    paper_root = Path(value["paper_root"]).resolve()
    require(
        not runtime.is_relative_to(base.resolve())
        and not base.resolve().is_relative_to(runtime)
        and not runtime.is_relative_to(paper_root)
        and not paper_root.is_relative_to(runtime),
        "P3_DAILY_INDEPENDENT_OUTPUT_ROOT",
    )
    require(
        _pin(base / "contract.json")["sha256"] == value["base_contract_sha256"],
        "P3_DAILY_BASE_CONTRACT_PIN",
    )
    require(
        _pin(base / "manifest.json")["sha256"] == value["base_manifest_sha256"],
        "P3_DAILY_BASE_MANIFEST_PIN",
    )
    require(
        _pin(Path(value["calendar"]["path"]))["sha256"] == value["calendar"]["sha256"],
        "P3_DAILY_CALENDAR_PIN",
    )
    require(
        calendar_sessions(_read(value["calendar"]["path"]))
        == account_config(Path(value["paper_root"]))["calendar"],
        "P3_DAILY_ACCOUNT_CALENDAR",
    )
    for name, expected in value["model"]["files"].items():
        require(
            _pin(Path(value["model"]["root"]) / name)["sha256"] == expected,
            "P3_DAILY_FROZEN_MODEL_PIN",
        )
    require(1 <= value.get("batch_size", 100) <= 500, "P3_DAILY_BATCH")
    require(
        value["model"]["model_id"]
        == account_config(Path(value["paper_root"]))["model"]["model_id"],
        "P3_DAILY_MODEL_ID",
    )
    return value


def _bootstrap(config, root):
    """Read each accepted used shard once, retaining a 61-session feature tail."""
    import pandas as pd

    path = root / "bootstrap.json"
    if path.exists():
        result = _read(path)
        require(
            result["base_contract_sha256"] == config["base_contract_sha256"],
            "P3_DAILY_BOOTSTRAP_BINDING",
        )
        return result
    base = Path(config["base_source_root"])
    contract, manifest = _read(base / "contract.json"), _read(base / "manifest.json")
    master_document = _read(base / "master.json")
    if "master_sha256" in contract:
        require(
            _pin(base / "master.json")["sha256"] == contract["master_sha256"],
            "P3_DAILY_BASE_MASTER_PIN",
        )
    master = {row["code"]: row for row in master_document["rows"]}
    codes = sorted(
        code
        for code in contract["instruments"]
        if mainboard_code(code.replace(".", "").upper()) and master[code].get("type") == "1"
    )
    require(bool(codes), "P3_DAILY_MAINBOARD_SCOPE")
    files, retained_days = {}, set()
    for code in [*codes, "sh.510300"]:
        kind = "benchmark" if code == "sh.510300" else "daily"
        name = f"{kind}/{code}.parquet"
        source = base / name
        require(_pin(source) == manifest["files"][name], "P3_DAILY_BASE_USED_SHARD_PIN")
        target = root / "bootstrap" / f"{code}.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        original = pd.read_parquet(source)
        valid = (
            original["adjustment_valid"].fillna(False)
            & original["hfq_close"].gt(0)
            & original["close"].gt(0)
        )
        # Keep the original normalization anchor before retaining the recent
        # feature window. Re-basing a shortened window changes float32 inputs.
        selected = (
            pd.concat([original.loc[valid].head(1), original.tail(61)])
            .drop_duplicates("date")
            .sort_values("date")
        )
        selected.to_parquet(target, index=False)
        retained_days.update(selected["date"].tolist())
        files[code] = str(target)
    result = {
        "sessions": sorted(retained_days),
        "last_session": contract["end"],
        "instruments": codes,
        "history_files": files,
        "master": {code: master[code] for code in codes},
        "feature_lookback_sessions": contract["feature_lookback_sessions"],
        "base_contract_sha256": config["base_contract_sha256"],
    }
    publish_once(path, result)
    return result


def capture_symbol(vendor, code, day, root):
    from scripts.collect_dynamic_pool import capture

    observations = {}
    for kind, flag in (("raw", "3"), ("hfq", "1")):
        observations[kind] = capture(
            vendor,
            {
                "code": code,
                "fields": pool.FIELDS,
                "start_date": day,
                "end_date": day,
                "frequency": "d",
                "adjustflag": flag,
            },
            root=root / kind,
        )
    return observations


def collect_batch(config, root, bootstrap, day, *, vendor=None, before_login=None):
    """One bounded batch, releasing the existing nonblocking vendor lease."""
    from scripts.extend_dynamic_pool import data_vendor_session

    collection = root / "collection" / day
    collection.mkdir(parents=True, exist_ok=True)
    codes = [*bootstrap["instruments"], "sh.510300"]
    records = {
        code: _read(collection / (code + ".json"))
        for code in codes
        if (collection / (code + ".json")).exists()
    }
    missing = sorted(
        (code for code in codes if records.get(code, {}).get("state") != "OBSERVED"),
        key=lambda code: (records.get(code, {}).get("attempts", 0), code),
    )
    if missing:
        socket.setdefaulttimeout(30)
        vendor = vendor or import_module("baostock")
        with data_vendor_session(
            vendor, root=collection, lease_path=Path(config["vendor_lease_path"]),
            before_login=before_login,
        ):
            for code in missing[: config.get("batch_size", 100)]:
                record = {
                    "instrument": code,
                    "session": day,
                    "attempts": records.get(code, {}).get("attempts", 0) + 1,
                    "observed_at": clock_now().isoformat(),
                }
                try:
                    observations = capture_symbol(vendor, code, day, collection / "captures" / code)
                    available = all(
                        any(row["date"] == day for row in value["rows"])
                        for value in observations.values()
                    )
                    record.update(
                        state="OBSERVED" if available else "UNKNOWN", observations=observations
                    )
                    if not available:
                        record["error_code"] = "SESSION_SOURCE_ROWS_NOT_AVAILABLE"
                except Exception as error:
                    record.update(
                        state="UNKNOWN",
                        error_type=type(error).__name__,
                        error_code=_safe_error(error),
                    )
                record["observed_at"] = clock_now().isoformat()
                _write(collection / (code + ".json"), record)
                records[code] = record
                if record["state"] == "UNKNOWN" and "error_type" in record:
                    break
    return {
        "records": records,
        "total": len(codes),
        "attempted": len(records),
        "observed": sum(row["state"] == "OBSERVED" for row in records.values()),
    }


def _new_stock_row(bootstrap, code, day, record, history):
    mini = {
        "start": day,
        "end": day,
        "sessions": [day],
        "feature_lookback_sessions": 0,
        "segments": [{"name": "train", "start": day, "end": day}],
    }
    observations = record.get("observations", {})
    row = pool.build_daily(
        mini, bootstrap["master"][code], observations.get("raw"), observations.get("hfq")
    )[0]
    warmup = [*history[-bootstrap["feature_lookback_sessions"] :], row]
    feature = len(warmup) == bootstrap["feature_lookback_sessions"] + 1 and all(
        item.get("adjustment_valid") is True for item in warmup
    )
    row["feature_valid"] = feature
    row["score_eligible"] = bool(
        feature and row["candidate"] and row["tradestatus"] == "1" and row["is_st"] == "0"
    )
    row["label"], row["label_endpoint"], row["label_eligible"] = None, None, False
    row["train_eligible"] = False
    return row


def materialize_day(config, root, bootstrap, state, day, progress):
    """Small forward snapshot and two providers, using existing quote writers."""
    import pandas as pd

    from qtrade.research.combinatorial_data import (
        _write_provider_calendars,
        _write_provider_symbol,
        normalize_quotes,
    )
    from qtrade.research.personal.source_controls import raw_quote_shard

    output = root / "snapshots" / day / uuid4().hex
    output.mkdir(parents=True)
    calendar = account_config(Path(config["paper_root"]))["calendar"]
    future = [session for session in calendar if session > day][:3]
    require(bool(future), "P3_DAILY_CALENDAR_EXHAUSTED")
    prior = calendar[calendar.index(state["start_session"]) - 1]
    execution_days = [session for session in calendar if state["start_session"] <= session <= day]
    sessions = [*bootstrap["sessions"], *execution_days]
    source_days = [prior, *execution_days]
    providers = {kind: output / kind for kind in ("raw-provider", "feature-provider")}
    for kind, provider in providers.items():
        _write_provider_calendars(
            provider, source_days if kind == "raw-provider" else sessions, future
        )
        (provider / "instruments").mkdir()
        (provider / "instruments/all.txt").write_text(
            "".join(
                f"{code.replace('.', '').upper()}\t{sessions[0]}\t{day}\n"
                for code in bootstrap["instruments"]
            ),
            encoding="ascii",
        )
    source_files, daily_files, history_files, last_rows = {}, {}, {}, {}
    for code in bootstrap["instruments"]:
        history = pd.read_parquet(bootstrap["history_files"][code]).to_dict("records")
        for source_day in execution_days:
            source_record = root / "collection" / source_day / (code + ".json")
            record = _read(source_record) if source_record.exists() else {}
            row = _new_stock_row(bootstrap, code, source_day, record, history)
            history.append(row)
        history_path = output / "history" / (code + ".parquet")
        history_path.parent.mkdir(exist_ok=True)
        pd.DataFrame(history).to_parquet(history_path, index=False)
        history_files[code], last_rows[code] = str(history_path), row
        selected = [item for item in history if item["date"] in source_days]
        require(
            [item["date"] for item in selected] == source_days, "P3_DAILY_EXECUTION_SOURCE_GRID"
        )
        symbol = code.replace(".", "").upper()
        name = "daily/" + symbol + ".parquet"
        path = output / name
        path.parent.mkdir(exist_ok=True)
        pd.DataFrame(selected).to_parquet(path, index=False)
        source_files[name], daily_files[symbol] = _pin(path), name
        _write_provider_symbol(
            providers["raw-provider"], symbol, raw_quote_shard(selected, source_days)
        )
        _write_provider_symbol(
            providers["feature-provider"], symbol, normalize_quotes(pd.DataFrame(history), sessions)
        )
    # The benchmark's original observations are retained separately from stocks.
    benchmark = progress["records"].get("sh.510300", {})
    publish_once(output / "benchmark-observation.json", benchmark)
    manifest = {
        "schema_version": "qtrade.personal-p3-forward-raw-inputs.v1",
        "observed_at": clock_now().isoformat(),
        "sessions": source_days,
        "instruments": sorted(daily_files),
        "files": source_files,
        "daily_files": daily_files,
        "master": {
            code.replace(".", "").upper(): record for code, record in bootstrap["master"].items()
        },
        "base_source_contract_sha256": bootstrap["base_contract_sha256"],
        "actual_observed_symbols": progress["observed"],
        "expected_symbols": progress["total"],
        "historical_pit_certified": False,
        "live_trading_enabled": False,
    }
    if "alternate_source_audit" in progress:
        manifest["alternate_source"] = progress["alternate_source_audit"]
        manifest["benchmark_observation_sha256"] = _pin(output / "benchmark-observation.json")["sha256"]
    publish_once(output / "manifest.json", manifest)
    return {
        "root": str(output),
        "manifest_pin": _pin(output / "manifest.json")["sha256"],
        "history_files": history_files,
        "history_sessions": sessions,
        "last_rows": last_rows,
        "execution_sessions": execution_days,
        "feature_provider": str(providers["feature-provider"]),
        "raw_provider": str(providers["raw-provider"]),
        "observed_at": manifest["observed_at"],
    }


def generate_signal(config, bootstrap, bundle, day):
    import numpy as np
    import pandas as pd

    from qtrade.research import library_factors
    from qtrade.research.combinatorial_data import legacy_factors
    from qtrade.research.personal.market_preparation import _native_values

    calendar = account_config(Path(config["paper_root"]))["calendar"]
    following = calendar[calendar.index(day) + 1 :]
    if not following or clock_now() >= session_time(following[0], 9, 30):
        return {"state": "WAITING_CURRENT_CLOSE", "reason": "NO_RETROACTIVE_SIGNAL_OR_INTENT"}
    pending = status(Path(config["paper_root"]))["next_action"]
    if pending.get("session") == following[0] and pending.get("source_signal_session") == day:
        return {
            "state": "ALREADY_FROZEN",
            "intent_id": pending["intent_id"],
            "execution_session": following[0],
        }
    root = Path(bundle["root"])
    definitions = library_factors.library_definitions(source_revision=config["source_revision"])
    legacy = [item for item in definitions if item["alias"] in library_factors.ALIASES[:3]]
    native = [item for item in definitions if item["alias"] not in library_factors.ALIASES[:3]]
    candidates, parts = [], []
    for code, path in bundle["history_files"].items():
        daily = pd.read_parquet(path)
        symbol = code.replace(".", "").upper()
        part = legacy_factors(daily, bundle["history_sessions"], legacy, [day])
        part["instrument"] = symbol
        parts.append(part.reset_index().set_index(["datetime", "instrument"]))
        row = bundle["last_rows"][code]
        clean = all(
            row.get(field) is True
            for field in ("candidate", "raw_valid", "adjustment_valid", "score_eligible")
        )
        candidates.append(
            {
                "instrument": symbol,
                "vendor_instrument": code,
                "state": "ELIGIBLE" if clean else "UNKNOWN",
                "session": day,
                "raw_close": row.get("close"),
                "available_at": bundle["observed_at"],
                "reasons": [] if clean else row.get("exclusion_reasons", []),
                "historical_system_availability_proved": False,
            }
        )
    symbols = sorted(item["instrument"] for item in candidates)
    values = _native_values(Path(bundle["feature_provider"]), symbols, [day], native)
    features = pd.concat([pd.concat(parts).sort_index(), values], axis=1).reindex(
        columns=library_factors.ALIASES
    )
    require(not np.isinf(features.to_numpy()).any(), "P3_DAILY_NATIVE_FEATURES")
    features.to_parquet(root / "features.parquet")
    publish_once(root / "candidates.json", candidates)
    request = {
        "schema_version": "qtrade.personal-forward-signal.v1",
        "policy_id": "C0",
        "decision_session": following[0],
        "calendar": config["calendar"],
        "model": config["model"],
        "features": {
            "path": str(root / "features.parquet"),
            "sha256": _pin(root / "features.parquet")["sha256"],
            "source_data_pin": bundle["manifest_pin"],
        },
        "candidates": {
            "path": str(root / "candidates.json"),
            "sha256": _pin(root / "candidates.json")["sha256"],
        },
        "source": {
            "data_root": str(root),
            "data_pin": bundle["manifest_pin"],
            "last_expected_close": day,
            "ready_at": bundle["observed_at"],
            "state": "READY/FRESH",
            "used_inputs": {str(root / "manifest.json"): bundle["manifest_pin"]},
        },
    }
    publish_once(root / "signal-request.json", request)
    signal = archive_forward(request, Path(config["runtime_root"]) / "signals")
    if signal.get("state") == "READY":
        intent = freeze_intent(Path(config["paper_root"]), signal)
        return {
            "state": "FROZEN",
            "signal_run_id": signal["signal_run_id"],
            "intent_id": intent["intent_id"],
            "execution_session": intent["execution_session"],
        }
    return {"state": signal.get("state"), "reasons": signal.get("reasons")}


def tick(
    config, *, collector=collect_batch, materializer=materialize_day, predictor=generate_signal,
    source_only=False,
):
    """One resumable tick, with public state and no work before a real close."""
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_FALSE")
    root = Path(config["runtime_root"])
    root.mkdir(parents=True, exist_ok=True)
    now = clock_now()
    account = status(Path(config["paper_root"]))
    calendar = account_config(Path(config["paper_root"]))["calendar"]
    baseline = _read(Path(config["base_source_root"]) / "contract.json")["end"]
    path = root / "state.json"
    state = _read(path) if path.exists() else {"last_session": baseline, "processed_sessions": []}
    target = last_closed(calendar, now)
    pending = [
        day
        for day in calendar
        if state["last_session"] < day and (target is not None and day <= target)
    ]
    public = {
        "schema_version": "qtrade.personal-p3-daily-status.v1",
        "observed_at": now.isoformat(),
        "last_source_session": state["last_session"],
        "target_closed_session": target,
        "paper_start_session": account["start_session"],
        "paper_completed_sessions": account["completed_real_sessions"],
        "live_trading_enabled": False,
        "broker_orders_enabled": False,
        "online_auto_retraining": False,
        "model_fit_count": 0,
        "processor_fit_count": 0,
    }
    account_block = account.get("operational_block")
    if account_block is not None:
        public["account_block"] = account_block
    if not pending:
        following = [day for day in calendar if day > state["last_session"]]
        public.update(
            state="ACCOUNT_RECONCILIATION_REQUIRED" if account_block is not None else "WAITING_REAL_CLOSE",
            next_session=following[0] if following else None,
            next_collection_at=session_time(following[0], 16, 30).isoformat()
            if following
            else None,
        )
        _write(root / "status.json", public)
        return public
    try:
        bootstrap = _bootstrap(config, root)
        state.setdefault("history_files", bootstrap["history_files"])
        state.setdefault("history_sessions", bootstrap["sessions"])
        state.setdefault("start_session", account["start_session"])
        # The published market history and the PAPER account have separate checkpoints.
        day = pending[0]
        progress = collector(config, root, bootstrap, day)
        public.update(
            session=day,
            attempted_symbols=progress["attempted"],
            observed_symbols=progress["observed"],
            total_symbols=progress["total"],
        )
        if progress["attempted"] < progress["total"]:
            public["state"] = "COLLECTING_ACTUAL_DAILY_DATA"
        else:
            pending_bundle = state.get("pending_bundle")
            if pending_bundle:
                bundle = _read(pending_bundle)
            else:
                bundle = materializer(config, root, bootstrap, state, day, progress)
                bundle_path = Path(bundle["root"]) / "bundle.json"
                publish_once(bundle_path, bundle)
                state["pending_bundle"] = str(bundle_path)
                _write(path, state)
            settlement_request = {
                "schema_version": "qtrade.personal-p3-paper-settlement-request.v1",
                "market_observed_at": bundle["observed_at"],
                "native_request": {
                    "kind": "DAILY_FORWARD_RAW",
                    "source_root": bundle["root"],
                    "source_manifest": {"path": "manifest.json", "sha256": bundle["manifest_pin"]},
                    "provider_root": bundle["raw_provider"],
                    "execution_sessions": bundle["execution_sessions"],
                },
            }
            for evidence_name in ("corporate_actions", "regulatory_risk"):
                if config.get(evidence_name) is not None:
                    settlement_request["native_request"][evidence_name] = config[evidence_name]
            publish_once(Path(bundle["root"]) / "settlement-request.json", settlement_request)
            settled = account
            if account_block is None and not source_only:
                settled = settle_request(Path(config["paper_root"]), settlement_request)
            signal = ({"state": "PAPER_ACCOUNT_PRESERVED"} if source_only
                      else predictor(config, bootstrap, bundle, day))
            public.update(
                state="SESSION_COMPLETE"
                if settled["operational_block"] is None
                else "ACCOUNT_RECONCILIATION_REQUIRED",
                signal=signal,
                paper_completed_sessions=settled["completed_real_sessions"],
                account_block=settled["operational_block"],
            )
            state.update(
                last_session=day,
                history_files=bundle["history_files"],
                history_sessions=bundle["history_sessions"],
            )
            state.pop("pending_bundle", None)
            if day not in state["processed_sessions"]:
                state["processed_sessions"].append(day)
        _write(path, state)
    except Exception as error:
        public.update(
            state="RETRYING_DATA_OR_ACCOUNT",
            error_type=type(error).__name__,
            reason=_safe_error(error),
        )
    _write(root / "status.json", public)
    return public
