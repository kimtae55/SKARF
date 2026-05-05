#!/bin/bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "$0")/.." && pwd)
RESULTS_ROOT=${RESULTS_ROOT:-${PROJECT_ROOT}/results/examples/benchmark}
DATASET=${DATASET:-ADNI}
RUN_NAME=${RUN_NAME:-benchmark_hpc_$(date +%Y%m%d_%H%M%S)}
RUN_DIR="${RESULTS_ROOT}/${RUN_NAME}"
TUNING_DIR="${RUN_DIR}/tuning"
SHARD_DIR="${RUN_DIR}/shards"
TUNING_MANIFEST="${RUN_DIR}/tuning_manifest.tsv"
RUN_MANIFEST="${RUN_DIR}/run_manifest.tsv"
case "${DATASET}" in
  ADNI) DATA_PATH_DEFAULT="${PROJECT_ROOT}/data/ADNI/adni_baseline_imputed.csv" ;;
  METABRIC) DATA_PATH_DEFAULT="${PROJECT_ROOT}/data/METABRIC/metabric_baseline_imputed.csv" ;;
  NKI70) DATA_PATH_DEFAULT="${PROJECT_ROOT}/data/NKI70/nki70_baseline.csv" ;;
  *)
    echo "Unsupported DATASET: ${DATASET}. Use ADNI, METABRIC, or NKI70." >&2
    exit 1
    ;;
esac
DATA_PATH=${DATA_PATH:-${DATA_PATH_DEFAULT}}
WEIGHTS_JSON_DEFAULT="${PROJECT_ROOT}/data/${DATASET}/weights.json"
WEIGHTS_JSON=${WEIGHTS_JSON:-${WEIGHTS_JSON_DEFAULT}}
TEST_SIZES=${TEST_SIZES:-0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8}
N_REPS=${N_REPS:-50}
BASE_SEED=${BASE_SEED:-2026}
TUNE_SEED=${TUNE_SEED:-4242}
COX_LAM=${COX_LAM:-1}
LAM_GRID=${LAM_GRID:-0.00100,0.00195,0.00391,0.00781,0.01562,0.03125,0.12500,1.00000,3.16000, 10}
CV_FOLDS=${CV_FOLDS:-5}
FOREST_TREES=${FOREST_TREES:-50}
MODELS=${MODELS:-llm_ac,llm_rsf,ac,rsf}
TUNE_SBATCH="${PROJECT_ROOT}/slurm/run_benchmark_tuning_array.sbatch"
RUN_SBATCH="${PROJECT_ROOT}/slurm/run_benchmark_array.sbatch"

mkdir -p "${TUNING_DIR}" "${SHARD_DIR}"

if [[ ! -f "${DATA_PATH}" ]]; then
  echo "Dataset file not found: ${DATA_PATH}" >&2
  exit 1
fi
if [[ ! -f "${TUNE_SBATCH}" ]]; then
  echo "tuning sbatch file not found: ${TUNE_SBATCH}" >&2
  exit 1
fi
if [[ ! -f "${RUN_SBATCH}" ]]; then
  echo "run sbatch file not found: ${RUN_SBATCH}" >&2
  exit 1
fi

python - <<PY
from pathlib import Path

run_dir = Path(r'''${RUN_DIR}''')
tuning_dir = Path(r'''${TUNING_DIR}''')
shard_dir = Path(r'''${SHARD_DIR}''')
tuning_manifest = Path(r'''${TUNING_MANIFEST}''')
run_manifest = Path(r'''${RUN_MANIFEST}''')
test_sizes = [float(x) for x in r'''${TEST_SIZES}'''.split(',') if x.strip()]
n_reps = int(r'''${N_REPS}''')
base_seed = int(r'''${BASE_SEED}''')
tune_seed = int(r'''${TUNE_SEED}''')

tune_lines = ["test_size\tseed\toutput_json"]
for test_size in test_sizes:
    test_label = f"{test_size:.1f}"
    output_json = tuning_dir / f"test_size_{test_label}.json"
    tune_lines.append(f"{test_size:.1f}\t{tune_seed}\t{output_json}")
tuning_manifest.write_text("\n".join(tune_lines) + "\n")

run_lines = ["rep\ttest_size\tseed\toutput_json\ttune_json"]
for rep in range(n_reps):
    seed = base_seed + rep
    for test_size in test_sizes:
        test_label = f"{test_size:.1f}"
        output_json = shard_dir / f"test_size_{test_label}" / f"rep_{rep:03d}.json"
        tune_json = tuning_dir / f"test_size_{test_label}.json"
        run_lines.append(f"{rep}\t{test_size:.1f}\t{seed}\t{output_json}\t{tune_json}")
run_manifest.write_text("\n".join(run_lines) + "\n")

print(tuning_manifest)
print(run_manifest)
print(f"n_tuning_jobs={len(tune_lines)-1}")
print(f"n_run_jobs={len(run_lines)-1}")
PY

TUNING_JOB_COUNT=$(( $(wc -l < "${TUNING_MANIFEST}") - 1 ))
RUN_JOB_COUNT=$(( $(wc -l < "${RUN_MANIFEST}") - 1 ))
TUNING_ARRAY_END=$(( TUNING_JOB_COUNT - 1 ))
RUN_ARRAY_END=$(( RUN_JOB_COUNT - 1 ))

if [[ ${TUNING_JOB_COUNT} -le 0 ]]; then
  echo "No tuning jobs were generated." >&2
  exit 1
fi
if [[ ${RUN_JOB_COUNT} -le 0 ]]; then
  echo "No run jobs were generated." >&2
  exit 1
fi

echo "project_root=${PROJECT_ROOT}"
echo "run_dir=${RUN_DIR}"
echo "dataset=${DATASET}"
echo "tuning_manifest=${TUNING_MANIFEST}"
echo "run_manifest=${RUN_MANIFEST}"
echo "data_path=${DATA_PATH}"
echo "models=${MODELS}"
echo "n_tuning_jobs=${TUNING_JOB_COUNT}"
echo "n_run_jobs=${RUN_JOB_COUNT}"

case ",${MODELS}," in
  *,llm_ac,*|*,llm_rsf,*)
    if [[ ! -f "${WEIGHTS_JSON}" ]]; then
      echo "weights file not found: ${WEIGHTS_JSON}" >&2
      exit 1
    fi
    echo "weights_json=${WEIGHTS_JSON}"
    ;;
esac

TUNE_JOB_ID=$(sbatch \
  --array=0-"${TUNING_ARRAY_END}" \
  --export=ALL,PROJECT_ROOT="${PROJECT_ROOT}",DATASET="${DATASET}",TUNING_MANIFEST="${TUNING_MANIFEST}",WEIGHTS_JSON="${WEIGHTS_JSON}",DATA_PATH="${DATA_PATH}",LAM_GRID="${LAM_GRID}",CV_FOLDS="${CV_FOLDS}",MODELS="${MODELS}" \
  "${TUNE_SBATCH}" | awk '{print $4}')

echo "tune_job_id=${TUNE_JOB_ID}"

RUN_JOB_ID=$(sbatch \
  --dependency=afterok:"${TUNE_JOB_ID}" \
  --array=0-"${RUN_ARRAY_END}" \
  --export=ALL,PROJECT_ROOT="${PROJECT_ROOT}",DATASET="${DATASET}",MANIFEST_PATH="${RUN_MANIFEST}",WEIGHTS_JSON="${WEIGHTS_JSON}",DATA_PATH="${DATA_PATH}",COX_LAM="${COX_LAM}",FOREST_TREES="${FOREST_TREES}",MODELS="${MODELS}" \
  "${RUN_SBATCH}" | awk '{print $4}')

echo "run_job_id=${RUN_JOB_ID}"
