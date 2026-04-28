#!/bin/bash
#SBATCH --job-name=kasurv-adni
#SBATCH --output=kasurv_adni_%j.out
#SBATCH --account=torch_pr_474_general
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00

set -euo pipefail

module purge

SCRATCH_ROOT="/scratch/$USER"
REPO_DIR=${PROJECT_ROOT:-${SCRATCH_ROOT}/KASurv}
PYTHON_BIN=${PYTHON_BIN:-python3.12}
RESULTS_DIR=${RESULTS_DIR:-${REPO_DIR}/results}
RUN_DIR=${RUN_DIR:-${RESULTS_DIR}/adni_run_manual}
DATASET=${DATASET:-ADNI}
STAGE1_OUT=${STAGE1_OUT:?Set STAGE1_OUT before submitting.}
STAGE2_OUT=${STAGE2_OUT:?Set STAGE2_OUT before submitting.}
LLM_PROVIDER=${LLM_PROVIDER:?Set LLM_PROVIDER before submitting.}
LLM_MODEL=${LLM_MODEL:?Set LLM_MODEL before submitting.}
OVERLAY_PATH=${OVERLAY_PATH:-${SCRATCH_ROOT}/singularity/videomae_and_diffusion/overlay-50G-10M.ext3}
SIF_PATH=${SIF_PATH:-/share/apps/images/cuda11.8.86-cudnn8.7-devel-ubuntu22.04.2.sif}
USER_SITE="${SCRATCH_ROOT}/python_userbase/lib/python3.12/site-packages"
USER_BIN="${SCRATCH_ROOT}/python_userbase/bin"

mkdir -p "${RUN_DIR}" "$(dirname "${STAGE1_OUT}")" "$(dirname "${STAGE2_OUT}")"
cd "${REPO_DIR}"

echo "repo_dir=${REPO_DIR}"
echo "run_dir=${RUN_DIR}"
echo "dataset=${DATASET}"
echo "python_bin=${PYTHON_BIN}"
echo "stage1_out=${STAGE1_OUT}"
echo "stage2_out=${STAGE2_OUT}"
echo "llm_provider=${LLM_PROVIDER}"
echo "llm_model=${LLM_MODEL}"

export SINGULARITYENV_OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export SINGULARITYENV_ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-}"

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

'${PYTHON_BIN}' -u src/stage1.py \
  --dataset '${DATASET}' \
  --out '${STAGE1_OUT}'

'${PYTHON_BIN}' -u src/stage2.py \
  --stage1 '${STAGE1_OUT}' \
  --provider '${LLM_PROVIDER}' \
  --model '${LLM_MODEL}' \
  --out '${STAGE2_OUT}'
"
