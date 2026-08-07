#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 CHECKPOINT OUTPUT_DIR [GPU] [ROLLOUTS] [BASE_SEED] [NUM_ENVS]"
  exit 2
fi

CHECKPOINT="$1"
OUTPUT_DIR="$2"
GPU="${3:-4}"
ROLLOUTS="${4:-50}"
BASE_SEED="${5:-900000}"
NUM_ENVS="${6:-1}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
DP_ROOT="${DIFFUSION_POLICY_ROOT}"
PYTHON_BIN="${DP_PYTHON:-${GWM_PYTHON}}"

cd "${DP_ROOT}"
export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONPATH="${GWM_ROOT}/src:${ROBOCASA_ROOT}:${ROBOSUITE_ROOT}:${DP_ROOT}:${PYTHONPATH:-}"
export MPLCONFIGDIR="/tmp/graph_world_model_matplotlib"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WANDB_MODE=disabled
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

"${PYTHON_BIN}" eval_robocasa.py \
  --checkpoint "${CHECKPOINT}" \
  --output_dir "${OUTPUT_DIR}" \
  --device cuda:0 \
  --task_set PrepareCoffee \
  --num_rollouts "${ROLLOUTS}" \
  --num_envs "${NUM_ENVS}" \
  --split none \
  --base_seed "${BASE_SEED}" \
  --max_tries 3 \
  --overwrite
