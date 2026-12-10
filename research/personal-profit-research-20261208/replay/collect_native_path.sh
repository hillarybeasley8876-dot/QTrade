#!/usr/bin/env bash
# Collect and reconcile a terminal native study path. No account is executed here.
set -eu
umask 077

lane=${1:?native study path name required}
if [[ ! $lane =~ ^path-(rerank(-cash)?|affordable|cadence[15])-(v[1-9][0-9]*|actions[1-9][0-9]*)$ ]]; then
    printf 'Unknown native study path %s\n' "$lane" >&2
    exit 64
fi

N="${QTRADE_DATA_ROOT:?Set QTRADE_DATA_ROOT to the prepared research inputs}"
R="$N/personal-profit-research-20261208-v1/replay"
A="$N/personal-30k-long-term-profit-20261121-v1/h10-full-v1/resume-20261122-20360-v1"
S="$N/personal-30k-p4-20261116-v1/research-source-v2"
QPY="${QTRADE_NATIVE_PYTHON:-python3}"
P="$R/$lane"
O="$R/analysis/$lane"
REFERENCE=${2:-"$A/rank-ablation/extension58/native-m4"}
TOOLS=$(cd -- "$(dirname -- "$0")" && pwd)
exec_status="$P.exit"

if test ! -s "$exec_status"; then
    printf '%s awaits a direct native exit code\n' "$lane" >&2
    exit 75
fi
read -r native_exit < "$exec_status"
if test "$native_exit" -eq 0; then
    if test ! -s "$P/acceptance.json" || test ! -s "$REFERENCE/acceptance.json"; then
        printf '%s awaits complete native acceptances for candidate and reference\n' "$lane" >&2
        exit 75
    fi
    if [[ $REFERENCE == "$R/"* ]] && { test ! -s "$REFERENCE.exit" || test "$(cat "$REFERENCE.exit")" != 0; }; then
        printf '%s awaits direct exit 0 for its updated same-action reference\n' "$lane" >&2
        exit 75
    fi
    "$QPY" -B - "$P/request.json" "$REFERENCE/request.json" <<'PY'
import json
from pathlib import Path
import sys

def frozen(path):
    request = json.loads(Path(path).read_bytes())
    request.pop("profit_research_20261208", None)
    return request

if frozen(sys.argv[1]) != frozen(sys.argv[2]):
    raise ValueError("Candidate and reference differ in frozen native inputs")
PY
fi
mkdir -p "$R/analysis"
mkdir "$O"
cp "$exec_status" "$O/native.exit"
cp "$P.log" "$O/native.log"
if test -s "$P/request.json"; then
    cp "$P/request.json" "$O/request.json"
fi
if test "$native_exit" -ne 0; then
    for name in rejection.json completed-close-prefix.json; do
        if test -s "$P/S1/$name"; then
            cp "$P/S1/$name" "$O/$name"
        fi
    done
    if test -s "$O/rejection.json" && test -s "$O/completed-close-prefix.json"; then
        "$QPY" -B - "$O" "$P" <<'PY' > "$O/gate.json"
from decimal import Decimal
from hashlib import file_digest
import json
from pathlib import Path
import sys

out, native = map(Path, sys.argv[1:])
rejected = json.loads((out / "rejection.json").read_bytes())
positions = json.loads((out / "completed-close-prefix.json").read_bytes())["positions"]
first = rejected["context"]
orders_file = native / "S1/execution-orders.json"
orders = json.loads(orders_file.read_bytes())["orders"] if orders_file.is_file() else []
request = json.loads((out / "request.json").read_bytes())
if [row["session"] for row in positions] != request["execution_sessions"][:len(positions)]:
    raise ValueError("Confirmed closes do not equal a prefix of the registered study sessions")
contract = json.loads((native / "S1/contract.json").read_bytes())
peak, deepest = Decimal(contract["initial_cash_cny"]), Decimal(0)
peak_day = largest_drawdown_day = drawdown_peak_day = None
for row in positions:
    nav = Decimal(str(row["net_asset_value"])).quantize(Decimal("0.0001"))
    if nav > peak:
        peak, peak_day = nav, row["session"]
    drawdown = 1 - nav / peak
    if drawdown > deepest:
        deepest, largest_drawdown_day, drawdown_peak_day = drawdown, row["session"], peak_day
last = positions[-1] if positions else None
last_exposure = None if last is None else (
    Decimal(str(last["market_value"])) + Decimal(str(last.get("bonus_receivable_value_cny", 0)))
) / Decimal(str(last["net_asset_value"]))
pins = {}
for path in (native / "request.json", native / "S1/rejection.json", native / "S1/completed-close-prefix.json",
             orders_file, native / "S1/source-control-audit.json", native / "S1/contract.json"):
    if path.is_file():
        with path.open("rb") as handle:
            pins[str(path)] = file_digest(handle, "sha256").hexdigest()
print(json.dumps({"state": "NATIVE_INPUT_REJECTED", "native_exit": int((out / "native.exit").read_text()),
                  "rejection": rejected, "completed_closes": len(positions),
                  "last_completed_close": last,
                  "last_completed_stock_exposure_fraction": str(last_exposure) if last_exposure is not None else None,
                  "confirmed_prefix_maximum_drawdown": str(deepest) if positions else None,
                  "confirmed_prefix_drawdown_from": drawdown_peak_day,
                  "confirmed_prefix_drawdown_through": largest_drawdown_day,
                  "confirmed_prefix_drawdown_above_10_percent": deepest > Decimal("0.10") if positions else None,
                  "rejected_instrument_orders": [row for row in orders if row["instrument"] == first.get("instrument")],
                  "full_period_metrics": None, "input_sha256": pins}, indent=2))
PY
    fi
    printf '%s native process exited %s\n' "$lane" "$native_exit" >&2
    exit "$native_exit"
fi
stat -c '%Y %y %n' "$P/request.json" "$P/acceptance.json" "$exec_status" > "$O/native-timing.txt"
sha256sum "$P/request.json" "$P/acceptance.json" "$P/p3_metrics.csv" "$P/p3_daily.csv" "$P/p3_trades.csv" > "$O/native-artifacts.sha256"

export LIVE_TRADING_ENABLED=false PYTHONPATH="$S/src:$S" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
action_file=$("$QPY" -B -c 'import json,sys; from pathlib import Path; d=json.loads(Path(sys.argv[1]).read_bytes()); print(Path(d["corporate_actions"]["root"]) / "corporate-actions.json")' "$P/request.json")
attr_exit=0
nice -n 5 "$QPY" -B "$A/attribute_native_s1.py" --repo "$S" \
    --native-root "$P" --benchmark-hfq "$A/hu-shen-300-hfq-open.parquet" \
    --benchmark-sha256 96452fc881faf592af9d47b94f6afe0694b3242b9de1fd54f11bd234255a3db3 \
    --actions "$action_file" --output "$O/attribution" \
    > "$O/attribution.log" 2>&1 || attr_exit=$?
printf '%s\n' "$attr_exit" > "$O/attribution.exit"

gate=${TOOLS}/assess_replay.py
gate_exit=0
if test "$attr_exit" -eq 0; then
    "$QPY" -B "$gate" "$REFERENCE" "$P" \
        --attribution "$O/attribution/result.json" > "$O/gate.json" 2> "$O/gate.log" || gate_exit=$?
else
    "$QPY" -B "$gate" "$REFERENCE" "$P" \
        > "$O/gate.json" 2> "$O/gate.log" || gate_exit=$?
fi
printf '%s\n' "$gate_exit" > "$O/gate.exit"
passive_exit=0
"$QPY" -B "$TOOLS/match_daily_exposure.py" "$P" \
    "$N/personal-30k-p1-20261114-v1/benchmark-original.parquet" \
    "$A/hu-shen-300-hfq-open.parquet" "$O/passive" > "$O/passive.log" 2>&1 || passive_exit=$?
printf '%s\n' "$passive_exit" > "$O/passive.exit"
cadence_exit=0
if [[ $lane == path-cadence* ]]; then
    nice -n 5 "$QPY" -B "$TOOLS/read_cadence.py" "$REFERENCE" "$P" \
        > "$O/cadence.json" 2> "$O/cadence.log" || cadence_exit=$?
    printf '%s\n' "$cadence_exit" > "$O/cadence.exit"
fi
if test "$attr_exit" -ne 0; then
    printf '%s attribution exited %s\n' "$lane" "$attr_exit" >&2
    exit "$attr_exit"
fi
if test "$gate_exit" -ne 0; then
    printf '%s gate assessment exited %s\n' "$lane" "$gate_exit" >&2
    exit "$gate_exit"
fi
if test "$passive_exit" -ne 0; then
    printf '%s passive ETF diagnostic exited %s\n' "$lane" "$passive_exit" >&2
    exit "$passive_exit"
fi
if test "$cadence_exit" -ne 0; then
    printf '%s cadence diagnostic exited %s\n' "$lane" "$cadence_exit" >&2
    exit "$cadence_exit"
fi
cat "$O/gate.json"
