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
BASE_MODEL="${GROOT_BASE_MODEL:-${ROOT}/checkpoints/robocasa365_gr00t_n1_5}"
OUTPUT="${GROOT_OUTPUT_DIR:-${ROOT}/outputs/groot_oracle_current/${TASK}/seed_${SEED}}"
SAVE_STEPS="${SAVE_STEPS:-500}"
GRAPH_TOKENS="${GRAPH_TOKENS:-8}"
GRAPH_INPUT_VARIANT="${GRAPH_INPUT_VARIANT:-learned_query}"
GRAPH_FUSION_MODE="${GRAPH_FUSION_MODE:-append}"
GRAPH_DROPOUT_PROBABILITY="${GRAPH_DROPOUT_PROBABILITY:-0.0}"
ACTION_RESIDUAL_MAX_SCALE="${ACTION_RESIDUAL_MAX_SCALE:-0.1}"
LORA_RANK="${LORA_RANK:-0}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.0}"
LEARNING_RATE="${LEARNING_RATE:-3e-5}"
NPROC="$(awk -F, '{print NF}' <<<"${GPUS}")"
EXTRA_ARGS=()
if [[ "${FREEZE_BASE_MODEL:-0}" == "1" ]]; then EXTRA_ARGS+=(--freeze-base-model); fi
if [[ "${SAVE_FINAL_ONLY:-0}" == "1" ]]; then EXTRA_ARGS+=(--save-final-only); fi
if [[ "${BENCHMARK_ONLY:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--benchmark-only)
fi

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
  --save-steps "${SAVE_STEPS}" --workers 8 --seed "${SEED}" \
  --num-graph-tokens "${GRAPH_TOKENS}" \
  --graph-input-variant "${GRAPH_INPUT_VARIANT}" \
  --graph-fusion-mode "${GRAPH_FUSION_MODE}" \
  --graph-dropout-probability "${GRAPH_DROPOUT_PROBABILITY}" \
  --action-residual-max-scale "${ACTION_RESIDUAL_MAX_SCALE}" \
  --lora-rank "${LORA_RANK}" --lora-alpha "${LORA_ALPHA}" --lora-dropout "${LORA_DROPOUT}" \
  --learning-rate "${LEARNING_RATE}" \
  "${EXTRA_ARGS[@]}" 2>&1 | tee "${OUTPUT}/train.log"
