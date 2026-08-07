#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
ROOT="${GWM_ROOT}"
DATA="${ROBOCASA_DATA_ROOT}"
PY="${GWM_PYTHON}"
CACHE="${ROOT}/outputs/pretrain_human300_decoded_cache_10pct"
LOG_DIR="${ROOT}/outputs/robocasa365_graph_finetune/shared_cache_queue"
SHARDS="${GWM_CACHE_SHARDS:-32}"

mkdir -p "${CACHE}" "${LOG_DIR}"
export PYTHONPATH="${DATA}/code/robocasa:${DATA}/code/robosuite:${PYTHONPATH:-}"

pids=()
for ((shard=0; shard<SHARDS; shard++)); do
  "${PY}" "${ROOT}/scripts/data/build_human300_partial_decoded_cache.py" \
    --dataset-base "${DATA}/raw_datasets" --output "${CACHE}" \
    --fraction-denominator 10 --num-shards "${SHARDS}" --shard-id "${shard}" \
    > "${LOG_DIR}/decoded_cache_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "${pid}"
done

videos=$(find "${CACHE}" -type f -name '*.npy' | wc -l)
echo "[$(date -Is)] partial decoded cache complete: ${videos} files, $(du -sh "${CACHE}" | cut -f1)"

export GWM_OUTPUT_SUFFIX="cache10pct_gb2048_w8"
exec "${ROOT}/scripts/train/run_human300_shared_cache_fair.sh"
