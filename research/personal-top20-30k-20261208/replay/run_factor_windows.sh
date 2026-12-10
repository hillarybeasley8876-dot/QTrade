#!/usr/bin/env bash
set -eu
base="${QTRADE_DATA_ROOT:?Set QTRADE_DATA_ROOT to the prepared research inputs}"
project="$base/personal-top20-30k-20261208"
native="$base/trusted-alpha-research-20261104/p08-top20-late-mark-20261128-v1/source"
export LIVE_TRADING_ENABLED=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONPATH="$native/src:$native"
py="${QTRADE_NATIVE_PYTHON:-python3}"
tools_dir=$(cd -- "$(dirname -- "$0")" && pwd)
version="${1:?Specify a fresh replay suffix}"
cd "$project/replay"
pids=()
for record in \
  'tempered-full ../factors/development-scores-v1/tempered_reversal.csv 2025-01-03 2026-10-30' \
  'tempered-2026 ../factors/development-scores-v1/tempered_reversal.csv 2026-01-05 2026-10-30' \
  'tempered-tail ../factors/tail-scores-v1/tempered_reversal.csv 2026-11-03 2026-12-07' \
  'reversal5-full ../factors/development-scores-v1/legacy_reversal5.csv 2025-01-03 2026-10-30' \
  'linear5-dev ../factors/net-linear-v1/linear_h5.csv 2025-07-02 2026-10-30' \
  'linear5-tail ../factors/net-linear-v1/linear_h5.csv 2026-11-03 2026-12-07' \
  'linear3-tail ../factors/net-linear-v1/linear_h3.csv 2026-11-03 2026-12-07' \
  'pullback-tail ../factors/tail-scores-v1/momentum_pullback.csv 2026-11-03 2026-12-07'; do
  read -r name score start end <<< "$record"
  (
    "$py" -B "$tools_dir/run_replay.py" --scores "$score" --start "$start" --end "$end" --case native-4 \
      --output "$PWD/factor-$name-$version"
    echo "CASE_FINISHED $name"
  ) > "factor-$name-$version.log" 2>&1 &
  pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do
  wait "$pid" || fail=1
done
exit "$fail"
