#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${ROOT}/scripts/lib/paths.sh"
GPUS="${1:-6,7}"
BATCH="${2:-64}"
STEPS="${3:-26760}"
SEED="${SEED:-17}"
DATASET="${ROBOCASA_DATA_ROOT}/raw_datasets/v1.0/target/composite/KettleBoiling/20250814/lerobot"
DECODED_CACHE="${ROBOCASA_DATA_ROOT}/decoded_cache/KettleBoiling"
GRAPH_ROOT="${ROOT}/outputs/graph_gt/KettleBoiling"
GRAPH_CACHE="${ROOT}/graph_cache/groot_oracle/KettleBoiling"
BASE_MODEL="${ROOT}/checkpoints/robocasa365_gr00t_n1_5"
OUTPUT="${GROOT_OUTPUT_DIR:-${ROOT}/outputs/groot_baseline/KettleBoiling/seed_${SEED}}"
SAVE_STEPS="${SAVE_STEPS:-500}"
PYTHON="${ROOT}/.conda/graphwm/bin/python"
TRAIN="${ROOT}/scripts/train/train_groot_preparecoffee_oracle_feasibility.py"
NPROC="$(awk -F, '{print NF}' <<<"${GPUS}")"

"${PYTHON}" "${ROOT}/scripts/cache/preflight_groot_oracle_cache.py" \
  --task KettleBoiling --dataset "${DATASET}" --graph-root "${GRAPH_ROOT}" \
  --graph-cache-root "${GRAPH_CACHE}" --decoded-cache-root "${DECODED_CACHE}"

mkdir -p "${OUTPUT}"
export CUDA_VISIBLE_DEVICES="${GPUS}"
export PYTHONPATH="${ROOT}/src:${ROOT}/third_party/Isaac-GR00T:${PYTHONPATH:-}"
export HF_HOME="${ROOT}/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec "${PYTHON}" -m torch.distributed.run --standalone --nproc_per_node="${NPROC}" \
  "${TRAIN}" --condition baseline --dataset-path "${DATASET}" \
  --decoded-cache-root "${DECODED_CACHE}" --base-model-path "${BASE_MODEL}" \
  --output-dir "${OUTPUT}" --batch-size "${BATCH}" --max-steps "${STEPS}" \
  --save-steps "${SAVE_STEPS}" --workers 8 --seed "${SEED}" 2>&1 | tee "${OUTPUT}/train.log"
