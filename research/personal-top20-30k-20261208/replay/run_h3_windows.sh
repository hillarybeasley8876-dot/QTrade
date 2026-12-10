#!/usr/bin/env bash
set -eu
base="${QTRADE_DATA_ROOT:?Set QTRADE_DATA_ROOT to the prepared research inputs}"
project="$base/personal-top20-30k-20261208"
native="$base/trusted-alpha-research-20261104/p08-top20-late-mark-20261128-v1/source"
export LIVE_TRADING_ENABLED=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONPATH="$native/src:$native"
py="${QTRADE_NATIVE_PYTHON:-python3}"
tools_dir=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$project/replay"
fail=0
pids=()
for record in \
  '2025h2 2025-07-02 2025-12-31' \
  '2026q1 2026-01-06 2026-03-31' \
  '2026q2 2026-04-02 2026-06-30' \
  '2026late 2026-07-02 2026-10-30'; do
  read -r name start end <<< "$record"
  "$py" -B "$tools_dir/run_replay.py" --scores ../factors/net-linear-v1/linear_h3.csv --start "$start" --end "$end" \
      --case native-4 --output "$PWD/factor-linear3-$name-v1" > "factor-linear3-$name-v1.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid" || fail=1
done
exit "$fail"
