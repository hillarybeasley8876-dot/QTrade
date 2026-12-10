"""Incremental P3 tick clocks, retries and an actual native synthetic close."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime

import pandas as pd
import pytest
from test_personal_contract import risk_scenario, software_contract
from test_personal_p3_paper import DAYS, freeze_first, signal, stamp
from test_personal_p3_paper import account as account

from qtrade.research import dynamic_pool as pool
from qtrade.research import personal_forward_signals as forward
from qtrade.research import personal_p3_daily as daily
from qtrade.research import personal_p3_paper as paper
from qtrade.research.personal.contract import digest
from qtrade.research.personal_p3_strategy import P3Policy, p3_contract


@pytest.fixture(autouse=True)
def synthetic_source_clock(monkeypatch):
    class SyntheticDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            value = stamp("2026-11-30T18:00:00")
            return value.astimezone(tz) if tz is not None else value

    monkeypatch.setattr(pool, "datetime", SyntheticDatetime)


@pytest.fixture
def config(account, tmp_path):
    root, _, _ = account
    freeze_first(root)
    base = tmp_path / "base"
    base.mkdir()
    daily._write(base / "contract.json", {"end": DAYS[0]})
    return {
        "base_source_root": str(base),
        "runtime_root": str(tmp_path / "daily"),
        "paper_root": str(root),
        "batch_size": 2,
    }


@pytest.mark.parametrize("instant", ["2026-11-15T22:00:00", "2026-11-16T16:29:59"])
def test_waiting_real_close_never_collects(config, monkeypatch, instant):
    monkeypatch.setattr(daily, "clock_now", lambda: stamp(instant))

    def forbidden(*args):
        raise AssertionError("NO_COLLECTION_BEFORE_ACTUAL_CLOSE")

    result = daily.tick(config, collector=forbidden)
    assert result["state"] == "WAITING_REAL_CLOSE"
    assert result["next_session"] == DAYS[1]
    assert result["next_collection_at"] == "2026-11-16T16:30:00+08:00"
    assert result["model_fit_count"] == 0 and result["paper_completed_sessions"] == 0
    assert "base_source_root" not in json.dumps(result)


def test_first_post_close_tick_is_bounded_and_retryable(config, monkeypatch):
    monkeypatch.setattr(daily, "clock_now", lambda: stamp("2026-11-16T16:30:00"))
    monkeypatch.setattr(
        daily, "_bootstrap", lambda *args: {"history_files": {}, "sessions": DAYS[:1]}
    )
    calls = []

    def collect(*args):
        calls.append(args[-1])
        return {"attempted": 1, "observed": 1, "total": 2}

    result = daily.tick(config, collector=collect)
    assert result["state"] == "COLLECTING_ACTUAL_DAILY_DATA"
    assert calls == [DAYS[1]] and result["attempted_symbols"] == 1
    assert daily.tick(config, collector=collect)["state"] == "COLLECTING_ACTUAL_DAILY_DATA"
    assert calls == [DAYS[1], DAYS[1]]


def observation(code, day, flag):
    values = {field: "10.01" for field in ["open", "high", "low", "close", "preclose"]}
    values.update(
        date=day,
        code=code,
        volume="10000000",
        amount="100100000",
        adjustflag=flag,
        tradestatus="1",
        isST="0",
    )
    return {
        "request": {
            "code": code,
            "fields": pool.FIELDS,
            "start_date": day,
            "end_date": day,
            "frequency": "d",
            "adjustflag": flag,
        },
        "sdk_error_code": "0",
        "historical_available_at": None,
        "historical_pit_certified": False,
        "body_complete": True,
        "query_started_at": day + "T17:00:00+08:00",
        "observed_at": day + "T17:00:01+08:00",
        "rows": [values],
    }


@contextmanager
def vendor_session(*args, **kwargs):
    yield


def test_capture_retry_keeps_successes_and_releases_poisoned_batch(tmp_path, monkeypatch):
    import scripts.extend_dynamic_pool as extension

    monkeypatch.setattr(extension, "data_vendor_session", vendor_session)
    bootstrap = {"instruments": ["sh.600000", "sh.600001"]}
    calls = []

    def capture(vendor, code, day, root):
        calls.append(code)
        if code == "sh.600000" and calls.count(code) == 1:
            raise TimeoutError("private://credential-path")
        return {"raw": observation(code, day, "3"), "hfq": observation(code, day, "1")}

    monkeypatch.setattr(daily, "capture_symbol", capture)
    config = {"batch_size": 2, "vendor_lease_path": str(tmp_path / "vendor.lock")}
    first = daily.collect_batch(config, tmp_path, bootstrap, DAYS[1], vendor=object())
    assert first["attempted"] == 2 and first["observed"] == 1
    second = daily.collect_batch(config, tmp_path, bootstrap, DAYS[1], vendor=object())
    assert second["attempted"] == 3 and second["observed"] == 3
    assert calls.count("sh.510300") == 1
    record = daily._read(tmp_path / "collection" / DAYS[1] / "sh.600000.json")
    assert record["attempts"] == 2 and record["state"] == "OBSERVED"


def test_new_row_uses_real_raw_hfq_and_preserves_unknowns():
    bootstrap = {
        "master": {"sh.600000": {"code": "sh.600000", "ipoDate": "2000-01-01"}},
        "feature_lookback_sessions": 1,
    }
    record = {
        "observations": {
            "raw": observation("sh.600000", DAYS[1], "3"),
            "hfq": observation("sh.600000", DAYS[1], "1"),
        }
    }
    row = daily._new_stock_row(
        bootstrap, "sh.600000", DAYS[1], record, [{"adjustment_valid": True}]
    )
    assert row["raw_valid"] and row["score_eligible"] and row["buy_eligible"]
    assert row["close"] == 10.01 and row["label"] is None and row["train_eligible"] is False
    missing = daily._new_stock_row(
        bootstrap, "sh.600000", DAYS[1], {}, [{"adjustment_valid": True}]
    )
    assert missing["raw_valid"] is False and missing["close"] is None
    assert missing["score_eligible"] is False


def test_actual_native_daily_tick_and_frozen_inference_fit_zero(tmp_path, monkeypatch):
    pytest.importorskip("qlib", reason="actual Qlib synthetic integration")
    import numpy as np
    from qlib.contrib.model.linear import LinearModel
    from qlib.data.dataset.processor import ZScoreNorm

    import scripts.extend_dynamic_pool as extension
    from qtrade.research.personal.exchange import native_source_fingerprint

    now = stamp("2026-11-16T18:00:00")
    for module in (daily, paper, forward):
        monkeypatch.setattr(module, "clock_now", lambda: now)

    def forbidden(*args, **kwargs):
        raise AssertionError("DAILY_FROZEN_MODEL_MUST_NEVER_FIT")

    monkeypatch.setattr(LinearModel, "fit", forbidden)
    monkeypatch.setattr(ZScoreNorm, "fit", forbidden)
    monkeypatch.setattr(extension, "data_vendor_session", vendor_session)
    monkeypatch.setattr(
        daily,
        "capture_symbol",
        lambda vendor, code, day, root: {
            "raw": observation(code, day, "3"),
            "hfq": observation(code, day, "1"),
        },
    )
    # Use the real collector under a synthetic no-network anonymous session.
    original_collect = daily.collect_batch

    def collect(config, root, bootstrap, day):
        return original_collect(config, root, bootstrap, day, vendor=object())

    base = tmp_path / "accepted-base"
    base.mkdir()
    history_days = [day.date().isoformat() for day in pd.bdate_range(end=DAYS[0], periods=61)]
    codes = ["sh.600000", "sh.600001"]
    master = {code: {"code": code, "type": "1", "ipoDate": "2000-01-01"} for code in codes}
    daily._write(base / "master.json", {"rows": list(master.values())})
    files = {}
    for code in [*codes, "sh.510300"]:
        records = []
        for day in history_days:
            record = {
                "observations": {
                    "raw": observation(code, day, "3"),
                    "hfq": observation(code, day, "1"),
                }
            }
            records.append(
                daily._new_stock_row(
                    {
                        "master": {code: {"code": code, "ipoDate": "2000-01-01"}},
                        "feature_lookback_sessions": 0,
                    },
                    code,
                    day,
                    record,
                    [],
                )
            )
        folder = "benchmark" if code == "sh.510300" else "daily"
        name = f"{folder}/{code}.parquet"
        target = base / name
        target.parent.mkdir(exist_ok=True)
        pd.DataFrame(records).to_parquet(target, index=False)
        files[name] = daily._pin(target)
    daily._write(
        base / "contract.json",
        {
            "end": DAYS[0],
            "sessions": history_days,
            "instruments": codes,
            "feature_lookback_sessions": 60,
        },
    )
    daily._write(base / "manifest.json", {"files": files})
    model = tmp_path / "model"
    model.mkdir()
    np.savez(model / "model-state.npz", coefficients=np.ones(9), intercept=np.array(0.0))
    np.savez(
        model / "processor-state.npz",
        mean=np.zeros(9),
        scale=np.ones(9),
        ignore=np.zeros(9, dtype=bool),
    )
    model_ref = {
        "root": str(model),
        "model_id": "b" * 64,
        "files": {
            name: daily._pin(model / name)["sha256"]
            for name in ["model-state.npz", "processor-state.npz"]
        },
    }
    first_signal = signal()
    first_signal["model"] = model_ref
    first_signal["content_hash"] = digest(
        {k: v for k, v in first_signal.items() if k != "content_hash"}
    )
    contract = p3_contract(
        software_contract(risk=risk_scenario(single_stock_cap="0.20")),
        P3Policy("S0"),
        unknown_bucket_cap="0.50",
    )
    contract = replace(contract, native_source_sha256=native_source_fingerprint())
    account_root = tmp_path / "paper"
    paper.initialize(
        account_root,
        calendar=DAYS,
        signal=first_signal,
        execution_contract=contract,
        now=stamp("2026-11-15T20:00:00"),
    )
    paper.freeze_intent(account_root, first_signal, now=stamp("2026-11-15T21:00:00"))
    daily._write(tmp_path / "calendar.json", DAYS)
    config = {
        "base_source_root": str(base),
        "runtime_root": str(tmp_path / "runtime"),
        "paper_root": str(account_root),
        "batch_size": 10,
        "vendor_lease_path": str(tmp_path / "vendor.lock"),
        "base_contract_sha256": daily._pin(base / "contract.json")["sha256"],
        "base_manifest_sha256": daily._pin(base / "manifest.json")["sha256"],
        "calendar": {
            "path": str(tmp_path / "calendar.json"),
            "sha256": daily._pin(tmp_path / "calendar.json")["sha256"],
        },
        "model": model_ref,
        "source_revision": "0" * 40,
    }
    result = daily.tick(config, collector=collect)
    assert result["state"] == "SESSION_COMPLETE", result
    assert result["paper_completed_sessions"] == 1 and result["signal"]["state"] == "FROZEN"
    assert paper.status(account_root)["next_action"]["session"] == DAYS[2]
    assert paper.status(account_root)["simulated_fill_count"] == 1
    assert daily.tick(config, collector=collect)["state"] == "WAITING_REAL_CLOSE"
    assert paper.status(account_root)["simulated_fill_count"] == 1
    now = stamp("2026-11-17T18:00:00")
    second = daily.tick(config, collector=collect)
    assert second["state"] == "SESSION_COMPLETE", second
    assert second["paper_completed_sessions"] == 2
    assert paper.status(account_root)["next_action"]["session"] == DAYS[3]
    assert paper.status(account_root)["simulated_fill_count"] == 1


@pytest.mark.parametrize("closed", [False, True])
def test_account_reconciliation_does_not_refetch_published_market_days(
    config, tmp_path, monkeypatch, closed
):
    from pathlib import Path

    now = "2026-11-18T16:30:00" if closed else "2026-11-18T16:29:59"
    monkeypatch.setattr(daily, "clock_now", lambda: stamp(now))
    block = {"state": "SETTLEMENT_REQUIRES_RECONCILIATION"}
    monkeypatch.setattr(daily, "status", lambda _path: {
        "start_session": DAYS[1],
        "completed_real_sessions": 0,
        "operational_block": block,
    })
    monkeypatch.setattr(daily, "_bootstrap", lambda *_args: {
        "history_files": {}, "sessions": DAYS[:3],
    })
    root = Path(config["runtime_root"])
    daily._write(root / "state.json", {"last_session": DAYS[2], "processed_sessions": DAYS[1:3]})
    calls = []

    def collect(_config, _root, _bootstrap, day):
        calls.append(day)
        return {"attempted": 1, "observed": 1, "total": 1}

    def materialize(_config, _root, _bootstrap, _state, day, _progress):
        return {
            "root": str(tmp_path / "new-bundle"),
            "observed_at": now + "+08:00",
            "manifest_pin": "a" * 64,
            "raw_provider": str(tmp_path / "raw-source"),
            "execution_sessions": DAYS[1:],
            "history_files": {},
            "history_sessions": DAYS,
        }

    def forbidden(*_args):
        pytest.fail("Automatic settlement attempted on a blocked account")

    monkeypatch.setattr(daily, "settle_request", forbidden)
    result = daily.tick(
        config, collector=collect, materializer=materialize,
        predictor=lambda *_args: {"state": "WAITING_PROSPECTIVE_INTENT"},
    )
    assert result["state"] == "ACCOUNT_RECONCILIATION_REQUIRED"
    assert result["account_block"] == block
    assert calls == ([DAYS[3]] if closed else [])
    assert daily._read(root / "state.json")["last_session"] == DAYS[3 if closed else 2]


@pytest.mark.parametrize("code", ["10001011", "0"])
def test_vendor_transport_closes_under_lease_on_login_failure_or_logout(
    tmp_path, monkeypatch, code
):
    import socket
    from types import ModuleType, SimpleNamespace

    pytest.importorskip("fcntl")
    import scripts.extend_dynamic_pool as extension

    local, peer = socket.socketpair()
    monkeypatch.setattr(extension.importlib, "import_module", lambda _name: sdk_context)
    sdk_context = SimpleNamespace(default_socket=local)
    vendor = ModuleType("baostock")
    vendor.login = lambda: SimpleNamespace(error_code=code)
    logged_out = []
    vendor.logout = lambda: logged_out.append(True)
    lease = tmp_path / "lease"
    try:
        if code == "0":
            with extension.data_vendor_session(vendor, root=tmp_path, lease_path=lease):
                assert local.fileno() >= 0
        else:
            with pytest.raises(ValueError, match="ANONYMOUS_VENDOR_LOGIN_FAILED"):
                with extension.data_vendor_session(vendor, root=tmp_path, lease_path=lease):
                    pytest.fail("A rejected login entered the market-data session")
        assert logged_out == ([True] if code == "0" else [])
        assert local.fileno() == -1 and not hasattr(sdk_context, "default_socket")
        assert peer.recv(1) == b""
        assert len(list((tmp_path / "session-attempts").glob("*.json"))) == 1
    finally:
        local.close()
        peer.close()


def test_provider_stop_is_checked_after_acquiring_lease_and_before_login(tmp_path):
    from types import SimpleNamespace

    fcntl = pytest.importorskip("fcntl")
    import scripts.extend_dynamic_pool as extension

    lease = tmp_path / "lease"
    vendor = SimpleNamespace(login=lambda: pytest.fail("Provider stop allowed a login"))

    def stopped():
        with lease.open("a") as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise ValueError("P3_SHARED_PROVIDER_STOPPED")

    with pytest.raises(ValueError, match="P3_SHARED_PROVIDER_STOPPED"):
        with extension.data_vendor_session(
            vendor, root=tmp_path, lease_path=lease, before_login=stopped
        ):
            pytest.fail("Provider stop entered the market-data session")
    assert not (tmp_path / "session-attempts").exists()
