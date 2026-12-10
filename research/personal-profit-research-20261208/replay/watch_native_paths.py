"""Read distinct direct native exit codes and progress in the isolated study."""

from datetime import datetime, timezone
import os
from pathlib import Path
import json
import re


ROOT = Path(os.environ.get("QTRADE_DATA_ROOT", Path.home() / "QTrade-data")) / 'personal-profit-research-20261208-v1/replay'
PATHS = (
    "path-rerank-v1", "path-rerank-cash-v1", "path-affordable-v1",
    "path-m4-actions59", "path-rerank-actions59", "path-rerank-cash-actions59",
    "path-cadence5-actions59", "path-cadence1-actions59",
    "path-m4-actions60", "path-cadence1-actions60",
    "path-m4-actions70", "path-cadence1-actions70",
    "path-m4-actions78", "path-cadence1-actions78",
)


def utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


def status(lane):
    native = ROOT / lane
    request = native / "request.json"
    accepted = native / "acceptance.json"
    code = ROOT / (lane + ".exit")
    log = ROOT / (lane + ".log")
    reject = native / "S1/rejection.json"
    exit_code = int(code.read_text()) if code.is_file() and code.stat().st_size else None
    progress_matches = re.findall(rb"([0-9]+)/440", log.read_bytes()) if log.is_file() else []
    state = "AWAITING_DIRECT_EXIT" if exit_code is None else "NATIVE_EXIT_NONZERO"
    result = {"state": state, "direct_native_exit": exit_code,
              "exit_recorded_at": utc(code.stat().st_mtime) if exit_code is not None else None,
              "request_recorded_at": utc(request.stat().st_mtime) if request.is_file() else None,
              "last_loop_count_unverified_as_settlement": int(progress_matches[-1]) if progress_matches else None}
    if exit_code == 0 and accepted.is_file():
        receipt = json.loads(accepted.read_bytes())
        result.update(state=receipt["state"], result_id=receipt["result_id"],
                      confirmed_closes=receipt["policies"]["S1"]["summary"]["completed_closes"])
    if reject.is_file():
        result["native_rejection"] = json.loads(reject.read_bytes())
    return result


if __name__ == "__main__":
    print(json.dumps({"observed_at": datetime.now(timezone.utc).isoformat(),
                      "paths": {lane: status(lane) for lane in PATHS}}, indent=2))
