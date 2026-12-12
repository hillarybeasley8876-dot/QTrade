#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${PKG_DIR}/.." && pwd)"

export LIVE_TRADING_ENABLED="false"
export QTRADE_RUNTIME_MODE="BACKTEST"
cd "${REPO_ROOT}"
export PYTHONPATH="${PKG_DIR}/src:${PKG_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${QTRADE_PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

BUNDLE_ROOT="${QTRADE_BUNDLE_ROOT:-${REPO_ROOT}/runtime/bundle_20261210/qtrade-data}"
OUTPUT_DIR="${QTRADE_PAPER_OUTPUT_DIR:-${PKG_DIR}/runtime/opt_backtest}"

EXTRA_ARGS=()
if [[ -n "${QTRADE_GDRIVE_FOLDER_ID:-}" ]]; then
  EXTRA_ARGS+=(--sync-gdrive-folder-id "${QTRADE_GDRIVE_FOLDER_ID}")
fi

exec "${PYTHON_BIN}" \
  "${SCRIPT_DIR}/run_daily_v3_paper_accounts.py" \
  --bundle-root "${BUNDLE_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  "${EXTRA_ARGS[@]}" "$@"
