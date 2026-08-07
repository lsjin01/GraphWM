#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNNER="${ROOT}/scripts/train/run_robocasa365_graph_finetune.sh"
QUEUE_DIR="${ROOT}/outputs/robocasa365_graph_finetune/shared_cache_queue"
GPUS="${GWM_GPUS:-0,1,2,3,4,5,6,7}"
GLOBAL_BATCH="${GWM_GLOBAL_BATCH:-2048}"
SEED="${GWM_SEED:-17}"

# The three arms share the same official Human300 initialization, dataset,
# graph cache and graph-frame index. Run them sequentially so MP4 decoding
# from one arm cannot starve another arm. Eight workers per rank keeps the
# 8-GPU run below the host's 124 physical cores.
export GWM_WORKERS_PER_GPU="${GWM_WORKERS_PER_GPU:-8}"
export GWM_OUTPUT_SUFFIX="${GWM_OUTPUT_SUFFIX:-sharedcache_gb${GLOBAL_BATCH}_w${GWM_WORKERS_PER_GPU}}"

mkdir -p "${QUEUE_DIR}"
exec > >(tee -a "${QUEUE_DIR}/pipeline.log") 2>&1

echo "[$(date -Is)] shared-cache fair queue start"
echo "gpus=${GPUS} global_batch=${GLOBAL_BATCH} workers_per_gpu=${GWM_WORKERS_PER_GPU}"
for mode in baseline current future; do
  echo "[$(date -Is)] start ${mode}"
  "${RUNNER}" "${mode}" "${GPUS}" full "${SEED}" "${GLOBAL_BATCH}"
  checkpoint_dir="${ROOT}/outputs/robocasa365_graph_finetune/${mode}/seed_${SEED}_${GWM_OUTPUT_SUFFIX}/checkpoints"
  if [[ -s "${checkpoint_dir}/latest.ckpt" ]]; then
    find "${checkpoint_dir}" -maxdepth 1 -type f -name 'epoch=*.ckpt' -delete
    echo "[$(date -Is)] retained latest checkpoint only: ${checkpoint_dir}"
  fi
  echo "[$(date -Is)] complete ${mode}"
done
echo "[$(date -Is)] shared-cache fair queue complete"
