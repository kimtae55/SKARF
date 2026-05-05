#!/bin/bash
#SBATCH --job-name=kasurv-bench-tune
#SBATCH --output=kasurv_bench_tune_%A_%a.out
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
OVERLAY_PATH=${OVERLAY_PATH:-${SCRATCH_ROOT}/singularity/videomae_and_diffusion/overlay-50G-10M.ext3}
SIF_PATH=${SIF_PATH:-/share/apps/images/cuda11.8.86-cudnn8.7-devel-ubuntu22.04.2.sif}
USER_SITE="${SCRATCH_ROOT}/python_userbase/lib/python3.12/site-packages"
USER_BIN="${SCRATCH_ROOT}/python_userbase/bin"
TUNING_MANIFEST=${TUNING_MANIFEST:?Set TUNING_MANIFEST before submitting.}
WEIGHTS_JSON=${WEIGHTS_JSON:-}
DATASET=${DATASET:-ADNI}
DATA_PATH=${DATA_PATH:-data/ADNI/adni_baseline_imputed.csv}
LAM_GRID=${LAM_GRID:-0.001,0.01,0.1,0.5,1,5,10}
CV_FOLDS=${CV_FOLDS:-5}
MODELS=${MODELS:-llm_ac,llm_rsf,ac,rsf}
TASK_ID=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required.}

mapfile -t MANIFEST_LINES < <(tail -n +2 "${TUNING_MANIFEST}")
if [[ ${TASK_ID} -ge ${#MANIFEST_LINES[@]} ]]; then
  echo "Array task ${TASK_ID} is out of range for tuning manifest ${TUNING_MANIFEST}" >&2
  exit 1
fi

IFS=$'\t' read -r TEST_SIZE SEED OUTPUT_JSON <<< "${MANIFEST_LINES[${TASK_ID}]}"
mkdir -p "$(dirname "${OUTPUT_JSON}")"
cd "${REPO_DIR}"

echo "repo_dir=${REPO_DIR}"
echo "tuning_manifest=${TUNING_MANIFEST}"
echo "task_id=${TASK_ID}"
echo "test_size=${TEST_SIZE}"
echo "seed=${SEED}"
echo "dataset=${DATASET}"
echo "data_path=${DATA_PATH}"
echo "output_json=${OUTPUT_JSON}"
echo "models=${MODELS}"
echo "lam_grid=${LAM_GRID}"
echo "cv_folds=${CV_FOLDS}"
if [[ -n "${WEIGHTS_JSON}" ]]; then
  echo "weights_json=${WEIGHTS_JSON}"
fi

WEIGHTS_ARG=""
if [[ -n "${WEIGHTS_JSON}" ]]; then
  WEIGHTS_ARG="--weights-json '${WEIGHTS_JSON}'"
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

'${PYTHON_BIN}' -u examples/benchmark.py \
  --dataset '${DATASET}' \
  --data-path '${DATA_PATH}' \
  --models '${MODELS}' \
  ${WEIGHTS_ARG} \
  --test-size '${TEST_SIZE}' \
  --seed '${SEED}' \
  --lam-grid '${LAM_GRID}' \
  --cv-folds '${CV_FOLDS}' \
  --tune-only \
  --output-json '${OUTPUT_JSON}'
"
