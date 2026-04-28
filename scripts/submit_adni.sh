#!/bin/bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  ./scripts/submit_adni.sh --provider <openai|anthropic> --model <model-name> [options]

Example:
  export OPENAI_API_KEY='...'
  ./scripts/submit_adni.sh --provider openai --model gpt-5.4

  export ANTHROPIC_API_KEY='...'
  ./scripts/submit_adni.sh --provider anthropic --model claude-sonnet-4-5

Options:
  --provider           LLM provider for Stage 2: openai or anthropic
  --model              Model name passed to src/stage2.py
  --dataset            Dataset name for Stage 1. Default: ADNI
  --stage1-out         Optional Stage 1 output JSON path
  --stage2-out         Optional Stage 2 output JSON path
  --job-name           Slurm job name. Default: kasurv-adni

Environment overrides:
  PROJECT_ROOT         Default: current repo root
  RESULTS_DIR          Default: <PROJECT_ROOT>/results
  RUN_DIR              Default: <RESULTS_DIR>/adni_run_<timestamp>
  PYTHON_BIN           Default: python3.12
EOF
}

PROVIDER="openai"
MODEL="gpt-5.4"
DATASET="ADNI"
STAGE1_OUT=""
STAGE2_OUT=""
JOB_NAME="kasurv-adni"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --provider)
      PROVIDER="${2:-}"
      shift 2
      ;;
    --model)
      MODEL="${2:-}"
      shift 2
      ;;
    --dataset)
      DATASET="${2:-}"
      shift 2
      ;;
    --stage1-out)
      STAGE1_OUT="${2:-}"
      shift 2
      ;;
    --stage2-out)
      STAGE2_OUT="${2:-}"
      shift 2
      ;;
    --job-name)
      JOB_NAME="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -z "${PROVIDER}" || -z "${MODEL}" ]]; then
  echo "--provider and --model are required" >&2
  usage
  exit 1
fi

if [[ "${PROVIDER}" != "openai" && "${PROVIDER}" != "anthropic" ]]; then
  echo "--provider must be 'openai' or 'anthropic'" >&2
  exit 1
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}
RESULTS_DIR=${RESULTS_DIR:-${PROJECT_ROOT}/results}
RUN_DIR=${RUN_DIR:-${RESULTS_DIR}/adni_run_$(date +%Y%m%d_%H%M%S)}
mkdir -p "${RUN_DIR}"

if [[ -z "${STAGE1_OUT}" ]]; then
  STAGE1_OUT="${RUN_DIR}/stage1/${DATASET,,}_stage1.json"
fi
if [[ -z "${STAGE2_OUT}" ]]; then
  STAGE2_OUT="${RUN_DIR}/stage2/${DATASET,,}_stage2_${PROVIDER}.json"
fi

mkdir -p "$(dirname "${STAGE1_OUT}")" "$(dirname "${STAGE2_OUT}")"

job_id=$(sbatch --parsable \
  --job-name="${JOB_NAME}" \
  --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},RESULTS_DIR=${RESULTS_DIR},RUN_DIR=${RUN_DIR},PYTHON_BIN=${PYTHON_BIN:-python3.12},DATASET=${DATASET},STAGE1_OUT=${STAGE1_OUT},STAGE2_OUT=${STAGE2_OUT},LLM_PROVIDER=${PROVIDER},LLM_MODEL=${MODEL}" \
  "${PROJECT_ROOT}/slurm/run_adni.sbatch")

echo "Submitted ADNI Stage 1/2 job: ${job_id}"
echo "Run directory: ${RUN_DIR}"
echo "Stage 1 output: ${STAGE1_OUT}"
echo "Stage 2 output: ${STAGE2_OUT}"
