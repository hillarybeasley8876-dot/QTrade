from datetime import datetime
from decimal import Decimal
from hashlib import sha256
import json

import pytest

from qtrade.research import dynamic_pool
from qtrade.research.personal_alternate_close import (
    DAILY_INPUT_SCHEMA, SESSION, _input, _observation, prepare_close,
)


def accepted_observation():
    price = {field: Decimal("5") for field in ("open", "high", "low", "close", "preclose")}
    bar = {**price, "volume": Decimal("10000"), "amount": Decimal("50000")}
    return _observation(
        "sh.600613", bar, "0",
        datetime.fromisoformat(SESSION + "T20:53:42+08:00"), "a" * 64,
        basis="MONEY_TREE_DAILY_KLINE")


def rows_from(observation):
    return dynamic_pool._source_rows(
        observation, code="sh.600613", start=SESSION, end=SESSION, adjustflag="3")


def test_alternate_observation_uses_its_own_source_binding():
    observation = accepted_observation()
    assert rows_from(observation)[SESSION]["close"] == "5"
    assert "sdk_error_code" not in observation


@pytest.mark.parametrize(
    "replacement",
    [
        {"sdk_error_code": "0"},
        {"observed_at": SESSION + "T14:59:59+08:00"},
        {"source_basis": "ETF_FACTOR_CONTINUITY_FROM_BAOSTOCK_HFQ"},
        {"input_manifest_sha256": "INVALID"},
    ],
)
def test_alternate_observation_rejects_mismatched_provenance(replacement):
    with pytest.raises(ValueError, match="DYNAMIC_POOL_ALTERNATE_SOURCE_BINDING_INVALID"):
        rows_from({**accepted_observation(), **replacement})


def test_alternate_observation_rejects_missing_raw_price():
    observation = accepted_observation()
    observation["rows"][0]["close"] = ""
    with pytest.raises(ValueError, match="DYNAMIC_POOL_ALTERNATE_SOURCE_ROW_INVALID"):
        rows_from(observation)


def daily_receipt(root, **changes):
    body = {
        "schema_version": DAILY_INPUT_SCHEMA,
        "session": "2026-12-01",
        "anchor_session": "2026-11-30",
        "anchor_manifest_sha256": "b" * 64,
        "anchor_benchmark_sha256": "c" * 64,
        "expected_prior_stock_raw": 2603,
        "expected_stock_raw": 2601,
        "expected_stock_adjusted": 2592,
        "factor_changed_instruments": ["sz.001309"],
        "required_observed_instruments": ["sh.510300", "sh.600613"],
        "live_trading_enabled": False,
        "broker_orders_enabled": False,
        "files": {},
        **changes,
    }
    path = root / "input-manifest.json"
    data = json.dumps(body).encode()
    path.write_bytes(data)
    return {"path": str(path), "sha256": sha256(data).hexdigest()}


def test_next_close_observation_uses_its_session_and_prefix_pin(tmp_path):
    _, _, window = _input(daily_receipt(tmp_path))
    prices = {field: Decimal("5.10") for field in ("open", "high", "low", "close", "preclose")}
    bar = {**prices, "volume": Decimal("100"), "amount": Decimal("510")}
    observation = _observation(
        "sh.600613", bar, "0", datetime.fromisoformat(window.session + "T18:26:22+08:00"),
        "a" * 64, basis="MONEY_TREE_DAILY_KLINE", window=window)
    assert observation["anchor_manifest_sha256"] == "b" * 64
    assert dynamic_pool._source_rows(
        observation, code="sh.600613", start=window.session, end=window.session, adjustflag="3",
    )[window.session]["close"] == "5.10"


def test_next_close_requires_preceding_trading_session(tmp_path, monkeypatch):
    receipt = daily_receipt(tmp_path, anchor_session="2026-11-27")
    config = {"runtime_root": str(tmp_path), "paper_root": str(tmp_path / "paper"),
              "calendar": {"path": "calendar.json", "sha256": "d" * 64}}
    monkeypatch.setattr(
        "qtrade.research.personal_alternate_close.account_config",
        lambda _: {"calendar": ["2026-11-27", "2026-11-30", "2026-12-01"]},
    )
    with pytest.raises(ValueError, match="PERSONAL_ALTERNATE_CALENDAR_SEQUENCE"):
        prepare_close(config, tmp_path, {}, "2026-12-01", receipt)


@pytest.mark.parametrize("changes", [
    {"live_trading_enabled": True},
    {"expected_stock_adjusted": 3000},
    {"required_observed_instruments": ["sh.600613"]},
])
def test_next_close_rejects_invalid_sealed_metadata(tmp_path, changes):
    with pytest.raises(ValueError, match="PERSONAL_ALTERNATE_INPUT"):
        _input(daily_receipt(tmp_path, **changes))
