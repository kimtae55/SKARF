#!/bin/bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  ./scripts/submit_simulation_array.sh <shard-count> [simulation args...]

Example:
  ./scripts/submit_simulation_array.sh 32 \
    --n-grid 100,200,300,500 \
    --p-grid 70 \
    --n-repeats 20 \
    --models cox_lasso,cox_weighted,weibull_aft,weibull_aft_weighted

Environment overrides:
  PROJECT_ROOT  Default: current repo root
  RESULTS_DIR   Default: <PROJECT_ROOT>/results
  PYTHON_BIN    Default: python3.12
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" || $# -lt 1 ]]; then
  usage
  exit 0
fi

SHARD_COUNT=$1
shift

if ! [[ "${SHARD_COUNT}" =~ ^[0-9]+$ ]] || [[ "${SHARD_COUNT}" -lt 1 ]]; then
  echo "shard-count must be a positive integer" >&2
  exit 1
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}
RESULTS_DIR=${RESULTS_DIR:-${PROJECT_ROOT}/results}
SLURM_DIR="${RESULTS_DIR}/slurm"
mkdir -p "${SLURM_DIR}"
ARGS_FILE="${SLURM_DIR}/simulation_args_$(date +%Y%m%d_%H%M%S)_$$.txt"
printf '%s\0' "$@" > "${ARGS_FILE}"

job_id=$(sbatch --parsable \
  --array="0-$((SHARD_COUNT-1))" \
  --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},RESULTS_DIR=${RESULTS_DIR},PYTHON_BIN=${PYTHON_BIN:-python3.12},SHARD_COUNT=${SHARD_COUNT},SIM_ARGS_FILE=${ARGS_FILE}" \
  "${PROJECT_ROOT}/slurm/run_simulation_shard.sbatch")

echo "Submitted shard array job: ${job_id}"
echo "Simulation args file: ${ARGS_FILE}"
echo "After completion, finalize with:"
echo "python ${PROJECT_ROOT}/scripts/merge_simulation_shards.py --shards-dir ${RESULTS_DIR}/shards --output-raw-csv ${RESULTS_DIR}/simulation_raw.csv --output-summary-csv ${RESULTS_DIR}/simulation_summary.csv --output-summary-png ${RESULTS_DIR}/simulation_summary.png --output-metadata ${RESULTS_DIR}/simulation_metadata.json"
