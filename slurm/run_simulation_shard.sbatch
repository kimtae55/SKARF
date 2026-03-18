#!/bin/bash
#SBATCH --job-name=kasurv-sim
#SBATCH --output=kasurv_sim_%A_%a.out
#SBATCH --account=torch_pr_474_general
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00

set -euo pipefail

module purge

SCRATCH_ROOT="/scratch/$USER"
PROJECT_ROOT=${PROJECT_ROOT:-${SCRATCH_ROOT}/KASurv}
PYTHON_BIN=${PYTHON_BIN:-python3.12}
RESULTS_DIR=${RESULTS_DIR:-${PROJECT_ROOT}/results}
SHARD_COUNT=${SHARD_COUNT:?Set SHARD_COUNT before submitting.}
TASK_ID=${SLURM_ARRAY_TASK_ID:?This script is intended for sbatch --array jobs.}
SIM_ARGS_FILE=${SIM_ARGS_FILE:-}

PYTHON_VERSION=$("${PYTHON_BIN}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
USER_SITE=$("${PYTHON_BIN}" -m site --user-site)
USER_BASE=$("${PYTHON_BIN}" -m site --user-base)
USER_BIN="${USER_BASE}/bin"

export PYTHONPATH="${USER_SITE}:${PYTHONPATH:-}"
export PATH="${USER_BIN}:${PATH}"
export MPLCONFIGDIR="${SCRATCH_ROOT}/matplotlib"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

mkdir -p "${RESULTS_DIR}/shards"
mkdir -p "${MPLCONFIGDIR}"
cd "${PROJECT_ROOT}"

echo "project_root=${PROJECT_ROOT}"
echo "results_dir=${RESULTS_DIR}"
echo "task_id=${TASK_ID}"
echo "shard_count=${SHARD_COUNT}"
echo "python_bin=${PYTHON_BIN}"
echo "python_version=${PYTHON_VERSION}"
echo "user_site=${USER_SITE}"
echo "user_base=${USER_BASE}"
echo "sim_args_file=${SIM_ARGS_FILE}"

SIM_ARGV=()
if [[ -n "${SIM_ARGS_FILE}" ]]; then
  if [[ ! -f "${SIM_ARGS_FILE}" ]]; then
    echo "Missing SIM_ARGS_FILE: ${SIM_ARGS_FILE}" >&2
    exit 1
  fi
  while IFS= read -r -d '' arg; do
    SIM_ARGV+=("${arg}")
  done < "${SIM_ARGS_FILE}"
fi

"${PYTHON_BIN}" -u src/simulation.py \
  --raw-only \
  --skip-overview \
  --no-progress \
  --shard-index ${TASK_ID} \
  --shard-count ${SHARD_COUNT} \
  --output-raw-csv ${RESULTS_DIR}/shards/simulation_raw_shard_${TASK_ID}.csv \
  --output-metadata ${RESULTS_DIR}/shards/simulation_metadata_shard_${TASK_ID}.json \
  --output-summary-csv ${RESULTS_DIR}/shards/unused_summary_${TASK_ID}.csv \
  --output-summary-png ${RESULTS_DIR}/shards/unused_summary_${TASK_ID}.png \
  --output-data-overview-png ${RESULTS_DIR}/shards/unused_overview_${TASK_ID}.png \
  "${SIM_ARGV[@]}"
