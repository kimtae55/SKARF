#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}
RESULTS_DIR=${RESULTS_DIR:-${PROJECT_ROOT}/results}
if [[ -z "${RUN_DIR:-}" ]]; then
  latest_run=$(find "${RESULTS_DIR}" -maxdepth 1 -type d -name 'simulation_run_*' | sort | tail -n 1)
  if [[ -z "${latest_run}" ]]; then
    echo "No simulation_run_* directory found under ${RESULTS_DIR}" >&2
    exit 1
  fi
  RUN_DIR="${latest_run}"
fi
PYTHON_BIN=${PYTHON_BIN:-python3.12}

exec "${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/merge_simulation_shards.py" \
  --shards-dir "${RUN_DIR}/shards" \
  --output-raw-csv "${RUN_DIR}/simulation_raw.csv" \
  --output-summary-csv "${RUN_DIR}/simulation_summary.csv" \
  --output-summary-png "${RUN_DIR}/simulation_summary.png" \
  --output-metadata "${RUN_DIR}/simulation_metadata.json"
