#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
ROOT="${GWM_ROOT}"
DATA="${ROBOCASA_DATA_ROOT}"
RAW=${DATA}/raw_datasets/v1.0/pretrain
PY="${GWM_PYTHON}"
OUT=${ROOT}/outputs/robocasa365_graph_finetune/queue
MANIFEST=${OUT}/pretrain300_tasks.txt
CACHE=${ROOT}/outputs/pretrain_human300_graph_cache
INDEX=${ROOT}/outputs/pretrain_human300_graph_frame_index
mkdir -p "${OUT}" "${CACHE}" "${INDEX}"

echo "[$(date -Is)] waiting for official Human300 download"
while tmux has-session -t gwm_human300_download 2>/dev/null; do sleep 30; done

export PYTHONPATH="${DATA}/code/robocasa:${DATA}/code/robosuite:${PYTHONPATH:-}"
"${PY}" "${ROOT}/scripts/data/write_pretrain300_manifest.py" --output "${MANIFEST}"

# Preflight requires every official task and every expected Human300 episode.
read -r present source_episodes < <("${PY}" - "${RAW}" "${MANIFEST}" <<'PY'
import sys
from pathlib import Path
root, manifest = Path(sys.argv[1]), Path(sys.argv[2])
wanted = set(manifest.read_text().splitlines())
datasets = [p for p in root.rglob('lerobot') if (p / 'data').is_dir()]
by_task = {p.parent.parent.name: p for p in datasets}
missing = sorted(wanted - by_task.keys())
if missing:
    print('missing tasks:', ','.join(missing), file=sys.stderr)
print(len(wanted & by_task.keys()), sum(1 for t in wanted if t in by_task for _ in (by_task[t] / 'data').rglob('episode_*.parquet')))
PY
)
[[ "${present}" -eq 300 ]] || { echo "download incomplete: ${present}/300 tasks"; exit 3; }
[[ "${source_episodes}" -eq 32043 ]] || { echo "expected 32043 episodes, found ${source_episodes}"; exit 3; }
echo "[$(date -Is)] source verified: 300 tasks / ${source_episodes} episodes"

# Three independent shards. --graph-only deliberately skips all RGB feature
# caching; raw observations continue to be decoded by the VLA dataloader.
pids=()
for shard in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((4 + shard)) "${PY}" "${ROOT}/scripts/data/cache_all_robocasa.py" \
    --data-root "${RAW}" --output-root "${CACHE}" --tasks-file "${MANIFEST}" \
    --graph-only --device cuda --shard-index "${shard}" --num-shards 4 \
    > "${OUT}/graph_cache_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "${pid}"; done
cached=$(find "${CACHE}" -name 'episode_*.npz' | wc -l)
[[ "${cached}" -eq 32043 ]] || { echo "expected 32043 graph caches, found ${cached}"; exit 4; }
echo "[$(date -Is)] graph cache complete: ${cached} episodes, $(du -sh "${CACHE}" | cut -f1)"

pids=()
for shard in 0 1 2 3; do
  "${PY}" "${ROOT}/scripts/data/cache_robocasa_graph_frame_index.py" \
    --data-root "${RAW}" --graph-root "${CACHE}" --output-root "${INDEX}" \
    --tasks-file "${MANIFEST}" --shard-index "${shard}" --num-shards 4 \
    > "${OUT}/frame_index_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "${pid}"; done
indexed=$(find "${INDEX}" -name 'episode_*.npz' | wc -l)
[[ "${indexed}" -eq 32043 ]] || { echo "expected 32043 frame indexes, found ${indexed}"; exit 5; }
echo "[$(date -Is)] frame index complete: ${indexed} episodes, $(du -sh "${INDEX}" | cut -f1)"

# Batch probe: 512/GPU OOM, 256/GPU completed. Use global batch 1024.
exec "${ROOT}/scripts/train/run_robocasa365_graph_finetune.sh" current 4,5,6,7 full 17 1024
