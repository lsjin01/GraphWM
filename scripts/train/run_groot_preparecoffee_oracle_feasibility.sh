#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${ROOT}/scripts/lib/paths.sh"
PYTHON="${ROOT}/third_party/Isaac-GR00T/.venv/bin/python"
TRAIN="${ROOT}/scripts/train/train_groot_preparecoffee_oracle_feasibility.py"
DATA="${ROBOCASA_DATA_ROOT}/raw_datasets/v1.0/target/composite/PrepareCoffee/20250812/lerobot"
GRAPH="${ROOT}/outputs/graph_gt/PrepareCoffee"
CACHE="${ROOT}/graph_cache/groot_oracle/PrepareCoffee"
DECODED_CACHE="${ROOT}/outputs/groot_preparecoffee_decoded_cache"
BASE="${ROOT}/checkpoints/robocasa365_gr00t_n1_5/gr00t_n1-5/multitask_learning/checkpoint-120000"
OUT="${ROOT}/outputs/groot_preparecoffee_oracle_feasibility"
CONDITION="${1:?usage: $0 baseline|oracle_current [gpus] [batch_per_gpu] [steps]}"
GPUS="${2:-0,1,2,3,4,5,6,7}"
BATCH="${3:-4}"
STEPS="${4:-2000}"
NPROC="$(awk -F, '{print NF}' <<<"${GPUS}")"

mkdir -p "${OUT}/${CONDITION}/seed_17"
export CUDA_VISIBLE_DEVICES="${GPUS}"
export PYTHONPATH="${ROOT}/src:${ROOT}/third_party/Isaac-GR00T:${PYTHONPATH:-}"
export HF_HOME="${ROOT}/.cache/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

"${PYTHON}" -m torch.distributed.run \
  --standalone --nproc_per_node="${NPROC}" \
  "${TRAIN}" \
  --condition "${CONDITION}" \
  --dataset-path "${DATA}" \
  --graph-root "${GRAPH}" \
  --graph-cache-root "${CACHE}" \
  --decoded-cache-root "${DECODED_CACHE}" \
  --base-model-path "${BASE}" \
  --output-dir "${OUT}/${CONDITION}/seed_17" \
  --batch-size "${BATCH}" \
  --max-steps "${STEPS}" \
  --save-steps 500 \
  --workers 8 \
  --seed 17 \
  2>&1 | tee "${OUT}/${CONDITION}/seed_17/train.log"
