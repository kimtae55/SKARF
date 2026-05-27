#!/bin/bash
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
RESULTS_ROOT=${RESULTS_ROOT:-${PROJECT_ROOT}/results/examples/benchmark}
DATASET=${DATASET:-ADNI}
DATASETS=${DATASETS:-}
RUN_NAME=${RUN_NAME:-benchmark_hpc_$(date +%Y%m%d_%H%M%S)}
TEST_SIZES=${TEST_SIZES:-0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8}
N_REPS=${N_REPS:-50}
BASE_SEED=${BASE_SEED:-2026}
TUNE_SEED=${TUNE_SEED:-4242}
COX_LAM=${COX_LAM:-1}
LAM_GRID=${LAM_GRID:-0.001,0.00316,0.01,0.0316,0.1,0.316,1,3.16,10}
CV_FOLDS=${CV_FOLDS:-5}
FOREST_TREES=${FOREST_TREES:-50}
MODELS=${MODELS:-llm_ac,llm_rsf,ac,rsf}
TUNE_SBATCH="${PROJECT_ROOT}/slurm/run_benchmark_tuning_array.sbatch"
RUN_SBATCH="${PROJECT_ROOT}/slurm/run_benchmark_array.sbatch"

resolve_dataset_path() {
  local dataset="$1"
  case "${dataset}" in
    ADNI) echo "${PROJECT_ROOT}/data/ADNI/adni_baseline_imputed.csv" ;;
    METABRIC) echo "${PROJECT_ROOT}/data/METABRIC/metabric_baseline_imputed_reduced.csv" ;;
    NKI70) echo "${PROJECT_ROOT}/data/NKI70/nki70_baseline.csv" ;;
    SUPPORT) echo "${PROJECT_ROOT}/data/SUPPORT/support_baseline_imputed.csv" ;;
    RHC) echo "${PROJECT_ROOT}/data/RHC/rhc_baseline_imputed.csv" ;;
    *)
      echo "Unsupported dataset: ${dataset}. Use ADNI, METABRIC, NKI70, SUPPORT, or RHC." >&2
      exit 1
      ;;
  esac
}

submit_one_dataset() {
  local dataset="$1"
  local run_name="$2"
  local run_dir="${RESULTS_ROOT}/${run_name}"
  local tuning_dir="${run_dir}/tuning"
  local shard_dir="${run_dir}/shards"
  local tuning_manifest="${run_dir}/tuning_manifest.tsv"
  local run_manifest="${run_dir}/run_manifest.tsv"
  local data_path_default
  local data_path
  local weights_json_default
  local weights_json
  local tuning_job_count
  local run_job_count
  local tuning_array_end
  local run_array_end
  local tune_job_id
  local run_job_id

  data_path_default=$(resolve_dataset_path "${dataset}")
  if [[ -n "${DATASETS}" ]]; then
    data_path="${data_path_default}"
    weights_json="${PROJECT_ROOT}/data/${dataset}/direct_weights_from_llm.json"
  else
    data_path=${DATA_PATH:-${data_path_default}}
    weights_json_default="${PROJECT_ROOT}/data/${dataset}/direct_weights_from_llm.json"
    weights_json=${WEIGHTS_JSON:-${weights_json_default}}
  fi

  mkdir -p "${tuning_dir}" "${shard_dir}"

  if [[ ! -f "${data_path}" ]]; then
    echo "Dataset file not found: ${data_path}" >&2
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

run_dir = Path(r'''${run_dir}''')
tuning_dir = Path(r'''${tuning_dir}''')
shard_dir = Path(r'''${shard_dir}''')
tuning_manifest = Path(r'''${tuning_manifest}''')
run_manifest = Path(r'''${run_manifest}''')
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

  tuning_job_count=$(( $(wc -l < "${tuning_manifest}") - 1 ))
  run_job_count=$(( $(wc -l < "${run_manifest}") - 1 ))
  tuning_array_end=$(( tuning_job_count - 1 ))
  run_array_end=$(( run_job_count - 1 ))

  if [[ ${tuning_job_count} -le 0 ]]; then
    echo "No tuning jobs were generated for ${dataset}." >&2
    exit 1
  fi
  if [[ ${run_job_count} -le 0 ]]; then
    echo "No run jobs were generated for ${dataset}." >&2
    exit 1
  fi

  echo "project_root=${PROJECT_ROOT}"
  echo "run_dir=${run_dir}"
  echo "dataset=${dataset}"
  echo "tuning_manifest=${tuning_manifest}"
  echo "run_manifest=${run_manifest}"
  echo "data_path=${data_path}"
  echo "models=${MODELS}"
  echo "n_tuning_jobs=${tuning_job_count}"
  echo "n_run_jobs=${run_job_count}"

  case ",${MODELS}," in
    *,llm_ac,*|*,llm_rsf,*)
      if [[ ! -f "${weights_json}" ]]; then
        echo "weights file not found: ${weights_json}" >&2
        exit 1
      fi
      echo "weights_json=${weights_json}"
      ;;
  esac

  tune_job_id=$(sbatch \
    --array=0-"${tuning_array_end}" \
    --export=ALL,PROJECT_ROOT="${PROJECT_ROOT}",DATASET="${dataset}",TUNING_MANIFEST="${tuning_manifest}",WEIGHTS_JSON="${weights_json}",DATA_PATH="${data_path}",LAM_GRID="${LAM_GRID}",CV_FOLDS="${CV_FOLDS}",MODELS="${MODELS}" \
    "${TUNE_SBATCH}" | awk '{print $4}')

  echo "tune_job_id=${tune_job_id}"

  run_job_id=$(sbatch \
    --dependency=afterok:"${tune_job_id}" \
    --array=0-"${run_array_end}" \
    --export=ALL,PROJECT_ROOT="${PROJECT_ROOT}",DATASET="${dataset}",MANIFEST_PATH="${run_manifest}",WEIGHTS_JSON="${weights_json}",DATA_PATH="${data_path}",COX_LAM="${COX_LAM}",FOREST_TREES="${FOREST_TREES}",MODELS="${MODELS}" \
    "${RUN_SBATCH}" | awk '{print $4}')

  echo "run_job_id=${run_job_id}"
}

if [[ -n "${DATASETS}" ]]; then
  IFS=',' read -r -a dataset_list <<< "${DATASETS}"
  for raw_dataset in "${dataset_list[@]}"; do
    dataset=$(echo "${raw_dataset}" | xargs)
    [[ -z "${dataset}" ]] && continue
    submit_one_dataset "${dataset}" "${RUN_NAME}_${dataset,,}"
  done
else
  submit_one_dataset "${DATASET}" "${RUN_NAME}"
fi
