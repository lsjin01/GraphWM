#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
ROOT="${GWM_ROOT}"
PYTHON="${GWM_PYTHON}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6}"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
exec "${PYTHON}" -m torch.distributed.run --standalone --nproc_per_node=3 \
  "${ROOT}/scripts/train/train_independent_robocasa_world_model.py" \
  --cache-root "${ROOT}/outputs/independent_wm_cache/PrepareCoffee" \
  --output-dir "${ROOT}/outputs/independent_world_model/robocasa_base_seed17" \
  --hidden-dim 512 --layers 8 --heads 8 --message-passing-steps 4 \
  --batch-size 32 --workers 8 --epochs 30 --seed 17
