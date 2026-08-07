#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
ROOT="${GWM_ROOT}"
PYTHON="${GWM_PYTHON}"
DATASET="${ROBOCASA_DATA_ROOT}/raw_datasets/v1.0/target/composite/PrepareCoffee/20250812/lerobot"
CACHE="${ROOT}/outputs/independent_wm_cache/PrepareCoffee"
LOG_ROOT="${ROOT}/outputs/logs/independent_robocasa_base"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p "${CACHE}" "${LOG_ROOT}"

pids=()
for shard in 0 1 2; do
  gpu=$((4 + shard))
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" "${ROOT}/scripts/data/cache_independent_robocasa.py" \
    --graph-root "${ROOT}/outputs/graph_gt/PrepareCoffee" \
    --scene-cache-root "${ROOT}/outputs/diffusion_graph_cache/PrepareCoffee" \
    --dataset-root "${DATASET}" \
    --decoded-root "${ROOT}/outputs/decoded_frame_cache/PrepareCoffee/20250812" \
    --output-root "${CACHE}" --device cuda --batch-size 512 \
    --shard-index "${shard}" --num-shards 3 \
    > "${LOG_ROOT}/cache_gpu${gpu}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "${pid}" || status=1; done
if [[ "${status}" != 0 ]]; then
  echo "cache generation failed" >&2
  exit "${status}"
fi

count=$(find "${CACHE}" -maxdepth 1 -name 'episode_*.npz' | wc -l)
if [[ "${count}" != 514 ]]; then
  echo "expected 514 cached episodes, found ${count}" >&2
  exit 1
fi
exec env CUDA_VISIBLE_DEVICES=4,5,6 "${ROOT}/scripts/train/run_independent_robocasa_base.sh" \
  > "${LOG_ROOT}/train.log" 2>&1
