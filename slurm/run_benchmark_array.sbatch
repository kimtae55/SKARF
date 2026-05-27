#!/bin/bash
#SBATCH --job-name=kasurv-bench
#SBATCH --output=kasurv_bench_%A_%a.out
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
MANIFEST_PATH=${MANIFEST_PATH:?Set MANIFEST_PATH before submitting.}
WEIGHTS_JSON=${WEIGHTS_JSON:-}
DATASET=${DATASET:-ADNI}
DATA_PATH=${DATA_PATH:-data/ADNI/adni_baseline_imputed.csv}
COX_LAM=${COX_LAM:-1}
FOREST_TREES=${FOREST_TREES:-50}
MODELS=${MODELS:-llm_ac,llm_rsf,ac,rsf}
TASK_ID=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required.}

mapfile -t MANIFEST_LINES < <(tail -n +2 "${MANIFEST_PATH}")
if [[ ${TASK_ID} -ge ${#MANIFEST_LINES[@]} ]]; then
  echo "Array task ${TASK_ID} is out of range for manifest ${MANIFEST_PATH}" >&2
  exit 1
fi

IFS=$'\t' read -r REP TEST_SIZE SEED OUTPUT_JSON TUNE_JSON <<< "${MANIFEST_LINES[${TASK_ID}]}"
if [[ ! -f "${TUNE_JSON}" ]]; then
  echo "Missing tuning file: ${TUNE_JSON}" >&2
  exit 1
fi

LLM_AC_LAM=$(python - <<PY
import json
from pathlib import Path
payload = json.loads(Path(r'''${TUNE_JSON}''').read_text())
print((payload.get('tuned_models') or payload.get('tuned_lambdas') or {}).get('llm_ac', {}).get('best_lambda', ${COX_LAM}))
PY
)
AC_LAM=$(python - <<PY
import json
from pathlib import Path
payload = json.loads(Path(r'''${TUNE_JSON}''').read_text())
print((payload.get('tuned_models') or payload.get('tuned_lambdas') or {}).get('ac', {}).get('best_lambda', ${COX_LAM}))
PY
)

mkdir -p "$(dirname "${OUTPUT_JSON}")"
cd "${REPO_DIR}"

echo "repo_dir=${REPO_DIR}"
echo "manifest_path=${MANIFEST_PATH}"
echo "task_id=${TASK_ID}"
echo "rep=${REP}"
echo "test_size=${TEST_SIZE}"
echo "seed=${SEED}"
echo "dataset=${DATASET}"
echo "data_path=${DATA_PATH}"
echo "output_json=${OUTPUT_JSON}"
echo "tune_json=${TUNE_JSON}"
echo "llm_ac_lam=${LLM_AC_LAM}"
echo "ac_lam=${AC_LAM}"
echo "models=${MODELS}"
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
  --cox-lam '${COX_LAM}' \
  --llm-ac-lam '${LLM_AC_LAM}' \
  --ac-lam '${AC_LAM}' \
  --forest-trees '${FOREST_TREES}' \
  --output-json '${OUTPUT_JSON}'
"
