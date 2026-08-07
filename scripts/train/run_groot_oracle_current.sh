#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${ROOT}/scripts/lib/paths.sh"
TASK="${1:?usage: $0 PrepareCoffee|KettleBoiling [gpus] [batch_per_gpu] [steps]}"
GPUS="${2:-6,7}"
BATCH="${3:-1}"
STEPS="${4:-2000}"
SEED="${SEED:-17}"

case "${TASK}" in
  PrepareCoffee)
    DATASET="${ROBOCASA_DATA_ROOT}/raw_datasets/v1.0/target/composite/PrepareCoffee/20250812/lerobot"
    ;;
  KettleBoiling)
    DATASET="${ROBOCASA_DATA_ROOT}/raw_datasets/v1.0/target/composite/KettleBoiling/20250814/lerobot"
    ;;
  *)
    echo "unsupported task: ${TASK}" >&2
    exit 2
    ;;
esac

PYTHON="${ROOT}/.conda/graphwm/bin/python"
TRAIN="${ROOT}/scripts/train/train_groot_preparecoffee_oracle_feasibility.py"
GRAPH_ROOT="${ROOT}/outputs/graph_gt/${TASK}"
GRAPH_CACHE="${ROOT}/graph_cache/groot_oracle/${TASK}"
DECODED_CACHE="${ROBOCASA_DATA_ROOT}/decoded_cache/${TASK}"
BASE_MODEL="${ROOT}/checkpoints/robocasa365_gr00t_n1_5"
OUTPUT="${GROOT_OUTPUT_DIR:-${ROOT}/outputs/groot_oracle_current/${TASK}/seed_${SEED}}"
SAVE_STEPS="${SAVE_STEPS:-500}"
NPROC="$(awk -F, '{print NF}' <<<"${GPUS}")"

"${PYTHON}" "${ROOT}/scripts/cache/preflight_groot_oracle_cache.py" \
  --task "${TASK}" --dataset "${DATASET}" --graph-root "${GRAPH_ROOT}" \
  --graph-cache-root "${GRAPH_CACHE}" --decoded-cache-root "${DECODED_CACHE}"

mkdir -p "${OUTPUT}"
export CUDA_VISIBLE_DEVICES="${GPUS}"
export PYTHONPATH="${ROOT}/src:${ROOT}/third_party/Isaac-GR00T:${PYTHONPATH:-}"
export HF_HOME="${ROOT}/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec "${PYTHON}" -m torch.distributed.run --standalone --nproc_per_node="${NPROC}" \
  "${TRAIN}" --condition oracle_current --dataset-path "${DATASET}" \
  --graph-root "${GRAPH_ROOT}" --graph-cache-root "${GRAPH_CACHE}" \
  --decoded-cache-root "${DECODED_CACHE}" --base-model-path "${BASE_MODEL}" \
  --output-dir "${OUTPUT}" --batch-size "${BATCH}" --max-steps "${STEPS}" \
  --save-steps "${SAVE_STEPS}" --workers 8 --seed "${SEED}" 2>&1 | tee "${OUTPUT}/train.log"
