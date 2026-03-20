#!/bin/bash
#SBATCH --job-name=kasurv-sim
#SBATCH --output=kasurv_sim_%A_%a.out
#SBATCH --account=torch_pr_474_general
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=48:00:00

set -euo pipefail

module purge

SCRATCH_ROOT="/scratch/$USER"
REPO_DIR=${PROJECT_ROOT:-${SCRATCH_ROOT}/KASurv}
PYTHON_BIN=${PYTHON_BIN:-python3.12}
RESULTS_DIR=${RESULTS_DIR:-${REPO_DIR}/results}
RUN_DIR=${RUN_DIR:-${RESULTS_DIR}/simulation_run_manual}
SHARD_COUNT=${SHARD_COUNT:?Set SHARD_COUNT before submitting.}
TASK_ID=${SLURM_ARRAY_TASK_ID:?This script is intended for sbatch --array jobs.}
SIM_ARGS_FILE=${SIM_ARGS_FILE:-}
OVERLAY_PATH=${OVERLAY_PATH:-${SCRATCH_ROOT}/singularity/videomae_and_diffusion/overlay-50G-10M.ext3}
SIF_PATH=${SIF_PATH:-/share/apps/images/cuda11.8.86-cudnn8.7-devel-ubuntu22.04.2.sif}
USER_SITE="${SCRATCH_ROOT}/python_userbase/lib/python3.12/site-packages"
USER_BIN="${SCRATCH_ROOT}/python_userbase/bin"

mkdir -p "${RUN_DIR}/shards"
cd "${REPO_DIR}"

echo "repo_dir=${REPO_DIR}"
echo "results_dir=${RESULTS_DIR}"
echo "run_dir=${RUN_DIR}"
echo "task_id=${TASK_ID}"
echo "shard_count=${SHARD_COUNT}"
echo "python_bin=${PYTHON_BIN}"
echo "overlay_path=${OVERLAY_PATH}"
echo "sif_path=${SIF_PATH}"
echo "sim_args_file=${SIM_ARGS_FILE}"

if [[ -n "${SIM_ARGS_FILE}" ]] && [[ ! -f "${SIM_ARGS_FILE}" ]]; then
  echo "Missing SIM_ARGS_FILE: ${SIM_ARGS_FILE}" >&2
  exit 1
fi

singularity exec --overlay "${OVERLAY_PATH}:ro" "${SIF_PATH}" /bin/bash -lc "
set -euo pipefail
source /ext3/env.sh
export PYTHONUSERBASE='${SCRATCH_ROOT}/python_userbase'
export PYTHONPATH='${USER_SITE}':\${PYTHONPATH:-}
export PATH='${USER_BIN}':\${PATH}
export MPLCONFIGDIR='${SCRATCH_ROOT}/matplotlib'
export OMP_NUM_THREADS='${SLURM_CPUS_PER_TASK:-4}'
mkdir -p '${SCRATCH_ROOT}/matplotlib'
cd '${REPO_DIR}'

SIM_ARGV=()
if [[ -n '${SIM_ARGS_FILE}' ]]; then
  while IFS= read -r -d '' arg; do
    SIM_ARGV+=(\"\${arg}\")
  done < '${SIM_ARGS_FILE}'
fi

'${PYTHON_BIN}' -u src/simulation.py \
  --raw-only \
  --skip-overview \
  --no-progress \
  --shard-index '${TASK_ID}' \
  --shard-count '${SHARD_COUNT}' \
  --output-raw-csv '${RUN_DIR}/shards/simulation_raw_shard_${TASK_ID}.csv' \
  --output-metadata '${RUN_DIR}/shards/simulation_metadata_shard_${TASK_ID}.json' \
  --output-summary-csv '${RUN_DIR}/shards/unused_summary_${TASK_ID}.csv' \
  --output-summary-png '${RUN_DIR}/shards/unused_summary_${TASK_ID}.png' \
  --output-data-overview-png '${RUN_DIR}/shards/unused_overview_${TASK_ID}.png' \
  \"\${SIM_ARGV[@]}\"
"
