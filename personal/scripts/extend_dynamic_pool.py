"""Bounded anonymous-data work in a separate immutable daily version.

The command never publishes current or changes any Paper, research or live head.
Independent audit and publication are separate caller-owned stages.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import os
import socket
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qtrade.research import dynamic_pool as pool
from qtrade.research import unified_daily_data as daily
from scripts.collect_dynamic_pool import RecordedResult, capture_partitioned
from scripts.collect_pit_evidence import rows


@contextlib.contextmanager
def data_vendor_session(
    vendor: Any, *, root: Path, lease_path: Path, before_login: Callable[[], None] | None = None
) -> Iterator[None]:
    """A new Linux data-service lease; never create the missing old state root.

    One finite process owns this lease. A vendor failure ends that process's
    batch; the next caller starts a fresh SDK session under its bounded policy.
    """
    import fcntl

    daily._require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
                   "LIVE_MUST_REMAIN_FALSE")
    daily._require(not lease_path.is_symlink(), "LEASE_SYMLINK_FORBIDDEN")
    lease_path.parent.mkdir(parents=True, exist_ok=True)
    with lease_path.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if before_login is not None:
            before_login()
        diagnostics = io.StringIO()
        started = datetime.now(UTC).isoformat()
        logged_in = False
        try:
            with contextlib.redirect_stdout(diagnostics):
                result = vendor.login()
            logged_in = result.error_code == "0"
            pool.write_json(root / "session-attempts" / (uuid.uuid4().hex + ".json"), {
                "operation": "ANONYMOUS_VENDOR_LOGIN", "started_at": started,
                "observed_at": datetime.now(UTC).isoformat(),
                "sdk_error_code": result.error_code,
                "transport_diagnostics": diagnostics.getvalue(),
                "state": "SUCCEEDED" if logged_in else "FAILED",
            })
            daily._require(logged_in, "ANONYMOUS_VENDOR_LOGIN_FAILED")
            yield
        finally:
            try:
                if logged_in:
                    with contextlib.redirect_stdout(io.StringIO()):
                        vendor.logout()
            finally:
                if getattr(vendor, "__name__", None) == "baostock":
                    # Login and logout failures can leave the SDK socket open.
                    context = importlib.import_module("baostock.common.context")
                    connection = vars(context).pop("default_socket", None)
                    if connection is not None:
                        connection.close()


def capture_reference(vendor: Any, *, operation: str, request: dict[str, str],
                      evidence_root: Path) -> dict[str, Any]:
    """Persist decoded reference observations with the actual collection clock."""
    started, diagnostics = datetime.now(UTC).isoformat(), io.StringIO()
    partial_rows: list[Any] = []
    response, observed_rows, error = None, [], None
    # The SDK's default 2,000-row metadata pages have returned a partial master
    # with error_code=0 after a socket timeout. Use smaller process-local pages
    # and still require a genuinely complete terminal page; never waive errors.
    constants, original_page_size = None, None
    if getattr(vendor, "__name__", None) == "baostock":
        constants = importlib.import_module("baostock.common.contants")
        original_page_size = constants.BAOSTOCK_PER_PAGE_COUNT
        constants.BAOSTOCK_PER_PAGE_COUNT = 200
    try:
        with contextlib.redirect_stdout(diagnostics):
            response = getattr(vendor, operation)(**request)
            observed_rows = rows(RecordedResult(response, partial_rows))
    except Exception as caught:
        error = caught
    finally:
        if constants is not None:
            constants.BAOSTOCK_PER_PAGE_COUNT = original_page_size
    observed = datetime.now(UTC).isoformat()
    terminal = len(response.data) if response is not None else None
    page_size = int(response.per_page_count) if response is not None else None
    if error is not None and response is not None:
        observed_rows = [dict(zip(response.fields, row, strict=True)) for row in partial_rows]
    result = {
        "source": "BaoStock " + operation, "request": request, "rows": observed_rows,
        "query_started_at": started, "observed_at": observed,
        "system_available_at": datetime.now(UTC).isoformat(),
        "historical_available_at": None, "historical_pit_certified": False,
        "sdk_error_code": getattr(response, "error_code", None),
        "body_complete": bool(error is None and not diagnostics.getvalue()
                              and terminal is not None and page_size is not None
                              and 0 <= terminal < page_size),
        "sdk_terminal_page_rows": terminal, "sdk_page_size": page_size,
        "transport_diagnostics": diagnostics.getvalue(), "raw_transport_bytes_captured": False,
    }
    if error is not None:
        result["error_type"] = type(error).__name__
        result["vendor_code"] = getattr(error, "vendor_code", None)
    pool.write_json(evidence_root / (operation + ".json"), result)
    if error is not None:
        raise error
    daily._observed_reference(result)
    return result


def collect_extension_batch(root: Path, vendor: Any, *, batch_size: int,
                            maximum_attempts: int = 1) -> dict[str, Any]:
    daily._require(batch_size >= 1 and maximum_attempts >= 1, "BATCH_BOUND_INVALID")
    daily.validate_extension_membership(root)
    contract = pool.read_json(root / "contract.json")
    if not (root / "manifest.json").exists():
        for code in ["sh.510300", *contract["instruments"]]:
            daily.recover_incomplete_symbol(root, code)
    progress = daily.extension_progress(root, maximum_attempts=maximum_attempts)
    if progress["status"] != "IN_PROGRESS":
        return progress
    attempted = []
    for code in progress["pending_symbols"][:batch_size]:
        receipt = daily.extend_symbol(root, code, capture_partitioned=capture_partitioned,
                                      vendor=vendor, maximum_attempts=maximum_attempts)
        attempted.append(receipt)
        if receipt["state"] != "SUCCEEDED":
            # SDK sockets may be poisoned by transport failure. Do not query
            # another security until a new finite process owns a fresh session.
            break
    result = daily.extension_progress(root, maximum_attempts=maximum_attempts)
    result["batch_attempts"] = attempted
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mode", choices=["init", "collect", "seal"], required=True)
    parser.add_argument("--base-root", type=Path)
    parser.add_argument("--legacy-universe", type=Path)
    parser.add_argument("--base-manifest-sha256")
    parser.add_argument("--base-acceptance-sha256")
    parser.add_argument("--end")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-attempts-per-symbol", type=int, default=1)
    parser.add_argument("--attempt-id", default=uuid.uuid4().hex)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--lease-path", type=Path,
                        default=Path("runtime/data/baostock-session.lock"))
    args = parser.parse_args()
    daily._require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
                   "LIVE_MUST_REMAIN_FALSE")
    daily._require(args.batch_size >= 1 and args.max_attempts_per_symbol >= 1,
                   "BATCH_BOUND_INVALID")
    daily._require(not args.result.exists(), "NEW_RESULT_REQUIRED")
    if args.mode == "seal":
        result = daily.seal_extension(args.root,
                                      maximum_attempts=args.max_attempts_per_symbol)
    else:
        socket.setdefaulttimeout(30)
        vendor = importlib.import_module("baostock")
        if args.mode == "init":
            daily._require(all((args.base_root, args.legacy_universe, args.end,
                                args.base_manifest_sha256, args.base_acceptance_sha256)),
                           "INITIALIZATION_ARGUMENTS_REQUIRED")
            # Login/reference captures live in a disjoint operation root so that
            # a failed init never turns a partially created version into a retry.
            evidence = args.root.parent / "initialization-attempts" / args.attempt_id
            daily._require(not evidence.exists(), "NEW_INITIALIZATION_ATTEMPT_REQUIRED")
            with data_vendor_session(vendor, root=evidence, lease_path=args.lease_path):
                master = capture_reference(vendor, operation="query_stock_basic", request={},
                                           evidence_root=evidence)
                base_contract = pool.read_json(args.base_root / "contract.json")
                calendar = capture_reference(vendor, operation="query_trade_dates", request={
                    "start_date": base_contract["start"], "end_date": args.end,
                }, evidence_root=evidence)
            daily.initialize_extension(
                base_root=args.base_root, output_root=args.root,
                legacy_catalogue_path=args.legacy_universe, master_record=master,
                calendar_record=calendar, end=args.end,
                base_manifest_sha256=args.base_manifest_sha256,
                base_acceptance_sha256=args.base_acceptance_sha256,
            )
            result = daily.extension_progress(args.root,
                                              maximum_attempts=args.max_attempts_per_symbol)
        else:
            with data_vendor_session(vendor, root=args.root, lease_path=args.lease_path):
                result = collect_extension_batch(args.root, vendor, batch_size=args.batch_size,
                                                  maximum_attempts=args.max_attempts_per_symbol)
    result["operation_attempt_id"] = args.attempt_id
    pool.write_json(args.result, result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
