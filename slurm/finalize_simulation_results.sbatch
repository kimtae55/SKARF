#!/bin/bash
#SBATCH --job-name=kasurv-sim-finalize
#SBATCH --output=kasurv_sim_finalize_%j.out
#SBATCH --account=torch_pr_474_general
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=96:00:00

set -euo pipefail

module purge

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}
SCRATCH_ROOT=${SCRATCH_ROOT:-/scratch/$USER}
OVERLAY_PATH=${OVERLAY_PATH:-${SCRATCH_ROOT}/singularity/videomae_and_diffusion/overlay-50G-10M.ext3}
SIF_PATH=${SIF_PATH:-/share/apps/images/cuda11.8.86-cudnn8.7-devel-ubuntu22.04.2.sif}
PYTHON_BIN=${PYTHON_BIN:-python3.12}
USER_SITE="${SCRATCH_ROOT}/python_userbase/lib/python3.12/site-packages"
USER_BIN="${SCRATCH_ROOT}/python_userbase/bin"

if [[ $# -ge 1 && -n "${1:-}" ]]; then
  RUN_DIR="$1"
elif [[ -n "${RUN_DIR:-}" ]]; then
  RUN_DIR="${RUN_DIR}"
else
  echo "Usage: sbatch finalize_simulation_results.sbatch <RUN_DIR>" >&2
  exit 1
fi

RUN_DIR=$(cd "${RUN_DIR}" && pwd)
RESULTS_DIR=$(cd "$(dirname "${RUN_DIR}")" && pwd)

echo "project_root=${PROJECT_ROOT}"
echo "results_dir=${RESULTS_DIR}"
echo "run_dir=${RUN_DIR}"
echo "python_bin=${PYTHON_BIN}"
echo "overlay_path=${OVERLAY_PATH}"
echo "sif_path=${SIF_PATH}"

singularity exec --overlay "${OVERLAY_PATH}:ro" "${SIF_PATH}" /bin/bash -lc "
set -euo pipefail
source /ext3/env.sh
export PYTHONUSERBASE='${SCRATCH_ROOT}/python_userbase'
export PYTHONPATH='${USER_SITE}':\${PYTHONPATH:-}
export PATH='${USER_BIN}':\${PATH}
export MPLCONFIGDIR='${SCRATCH_ROOT}/matplotlib'
mkdir -p '${SCRATCH_ROOT}/matplotlib'
cd '${PROJECT_ROOT}'

exec '${PYTHON_BIN}' '${PROJECT_ROOT}/scripts/merge_simulation_shards.py' \
  --shards-dir '${RUN_DIR}/shards' \
  --output-raw-csv '${RUN_DIR}/simulation_raw.csv' \
  --output-summary-csv '${RUN_DIR}/simulation_summary.csv' \
  --output-summary-png '${RUN_DIR}/simulation_summary.png' \
  --output-metadata '${RUN_DIR}/simulation_metadata.json'
"
