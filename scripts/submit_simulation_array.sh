#!/bin/bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  ./scripts/submit_simulation_array.sh <shard-count> [simulation args...]

Example:
 ./submit_simulation_array.sh 200 --inactive-beta-modes sparse,noisy --n-grid 100,200,300,500 --total-samples 1000 --p-grid 70,100,200,300,500,1000 --s-grid 11 --models cox_lasso,weibull_aft,cox_weighted,weibull_aft_weighted,cox_kasurv,weibull_aft_kasurv --rho-list 1.0,0.9,0.7,0.5 --l1-ratio-grid 0.0,0.5,1.0 --lam-grid 0.001,0.01,0.1,0.5,1,5,10 --cv-folds 5 --n-repeats 10 --seed 42 --alpha 3.0 --baseline-hazard 0.001 --censoring-hazard 0.002 --noise-kind uniform --ibs-num-times 15

Environment overrides:
  PROJECT_ROOT  Default: current repo root
  RESULTS_DIR   Default: <PROJECT_ROOT>/results
  RUN_DIR       Default: <RESULTS_DIR>/simulation_run_<timestamp>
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
RUN_DIR=${RUN_DIR:-${RESULTS_DIR}/simulation_run_$(date +%Y%m%d_%H%M%S)}
SLURM_DIR="${RUN_DIR}/slurm"
mkdir -p "${SLURM_DIR}"
ARGS_FILE="${SLURM_DIR}/simulation_args_$(date +%Y%m%d_%H%M%S)_$$.txt"
printf '%s\0' "$@" > "${ARGS_FILE}"

job_id=$(sbatch --parsable \
  --array="0-$((SHARD_COUNT-1))" \
  --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},RESULTS_DIR=${RESULTS_DIR},RUN_DIR=${RUN_DIR},PYTHON_BIN=${PYTHON_BIN:-python3.12},SHARD_COUNT=${SHARD_COUNT},SIM_ARGS_FILE=${ARGS_FILE}" \
  "${PROJECT_ROOT}/slurm/run_simulation_shard.sbatch")

echo "Submitted shard array job: ${job_id}"
echo "Run directory: ${RUN_DIR}"
echo "Simulation args file: ${ARGS_FILE}"
echo "After completion, finalize with:"
echo "sbatch ${PROJECT_ROOT}/slurm/finalize_simulation_results.sbatch ${RUN_DIR}"
