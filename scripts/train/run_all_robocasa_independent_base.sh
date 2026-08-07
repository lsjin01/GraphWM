#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
ROOT="${GWM_ROOT}"
PYTHON="${GWM_PYTHON}"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"

exec "${PYTHON}" -m torch.distributed.run --standalone --nproc_per_node=3 \
  "${ROOT}/scripts/train/train_independent_robocasa_world_model.py" \
  --cache-root "${ROOT}/outputs/independent_wm_cache_all" \
  --output-dir "${ROOT}/outputs/independent_world_model/robocasa_all_base_scratch100_seed17" \
  --hidden-dim 512 --layers 8 --heads 8 --message-passing-steps 4 \
  --batch-size 512 --workers 8 --epochs 100 --warmup-epochs 5 \
  --graph-mask-probability 0.15 --seed 17
