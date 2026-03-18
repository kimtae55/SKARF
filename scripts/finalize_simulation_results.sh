#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}
RESULTS_DIR=${RESULTS_DIR:-${PROJECT_ROOT}/results}
PYTHON_BIN=${PYTHON_BIN:-python3.12}

exec "${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/merge_simulation_shards.py" \
  --shards-dir "${RESULTS_DIR}/shards" \
  --output-raw-csv "${RESULTS_DIR}/simulation_raw.csv" \
  --output-summary-csv "${RESULTS_DIR}/simulation_summary.csv" \
  --output-summary-png "${RESULTS_DIR}/simulation_summary.png" \
  --output-metadata "${RESULTS_DIR}/simulation_metadata.json"
