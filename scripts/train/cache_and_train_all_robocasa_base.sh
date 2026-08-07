#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
ROOT="${GWM_ROOT}"
PYTHON="${GWM_PYTHON}"
DATA="${ROBOCASA_DATA_ROOT}/raw_datasets/v1.0/target/composite"
CACHE="${ROOT}/outputs/independent_wm_cache_all"
LOGS="${ROOT}/outputs/logs/independent_robocasa_all_base"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "${CACHE}" "${LOGS}"

mode="${1:-}"
cache_extra=()
log_prefix="cache"
if [[ "${mode}" == "--refresh-graphs" ]]; then
  cache_extra+=(--refresh-graphs)
  log_prefix="graph_refresh"
elif [[ -n "${mode}" ]]; then
  echo "usage: $0 [--refresh-graphs]" >&2
  exit 2
fi

pids=()
for shard in 0 1 2; do
  gpu=$((4 + shard))
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" "${ROOT}/scripts/data/cache_all_robocasa.py" \
    --data-root "${DATA}" --output-root "${CACHE}" --device cuda --batch-size 128 \
    --shard-index "${shard}" --num-shards 3 "${cache_extra[@]}" \
    >"${LOGS}/${log_prefix}_gpu${gpu}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "${pid}" || status=1; done
if [[ "${status}" != 0 ]]; then echo "all-task cache generation failed" >&2; exit 1; fi

"${PYTHON}" "${ROOT}/scripts/data/validate_all_robocasa_cache.py" \
  --data-root "${DATA}" --cache-root "${CACHE}" \
  --manifest "${CACHE}/cache_manifest.json" >"${LOGS}/cache_validation.log" 2>&1

exec env CUDA_VISIBLE_DEVICES=4,5,6 "${ROOT}/scripts/train/run_all_robocasa_independent_base.sh" \
  >"${LOGS}/train.log" 2>&1
