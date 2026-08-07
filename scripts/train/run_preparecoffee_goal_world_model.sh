#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
ROOT="${GWM_ROOT}"
GPU="${1:-0,1,2,3}"
EPOCHS="${2:-30}"
BATCH="${3:-512}"
export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
NPROC="$(( $(tr -cd ',' <<<"${GPU}" | wc -c) + 1 ))"
exec "$(gwm_python_tool torchrun)" --standalone --nproc_per_node="${NPROC}" \
  "${ROOT}/scripts/train/train_preparecoffee_goal_world_model.py" \
  --epochs "${EPOCHS}" --batch-size "${BATCH}" \
  --cache-root "${ROOT}/outputs/diffusion_graph_cache/PrepareCoffee" \
  --output-dir "${ROOT}/outputs/goal_world_model/PrepareCoffee_seed17"
