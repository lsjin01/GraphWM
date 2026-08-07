#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 CHECKPOINT OUTPUT_DIR [GPU] [ROLLOUTS] [BASE_SEED] [NUM_ENVS]"
  exit 2
fi

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
ROOT="${GWM_ROOT}"
DP_ROOT="${DIFFUSION_POLICY_ROOT}"
PYTHON_BIN="${GWM_PYTHON}"
CHECKPOINT="$1"
OUTPUT_DIR="$2"
GPU="${3:-0}"
ROLLOUTS="${4:-50}"
BASE_SEED="${5:-910000}"
NUM_ENVS="${6:-1}"

if [[ "${CHECKPOINT}" != /* ]]; then CHECKPOINT="${ROOT}/${CHECKPOINT}"; fi
if [[ "${OUTPUT_DIR}" != /* ]]; then OUTPUT_DIR="${ROOT}/${OUTPUT_DIR}"; fi

cd "${DP_ROOT}"
export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONPATH="${ROOT}/src:${ROBOCASA_ROOT}:${ROBOSUITE_ROOT}:${DP_ROOT}:${PYTHONPATH:-}"
export MPLCONFIGDIR="/tmp/graph_world_model_matplotlib"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl WANDB_MODE=disabled
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export ROBOCASA_GRAPH_CACHE_ROOT="${ROOT}/outputs/independent_wm_cache_all/KettleBoiling"
export ROBOCASA_GRAPH_FRAME_INDEX_ROOT="${ROOT}/outputs/kettleboiling_graph_frame_index"

"${PYTHON_BIN}" eval_robocasa.py \
  --checkpoint "${CHECKPOINT}" \
  --output_dir "${OUTPUT_DIR}" \
  --device cuda:0 \
  --task_set KettleBoiling \
  --num_rollouts "${ROLLOUTS}" \
  --num_envs "${NUM_ENVS}" \
  --split none \
  --base_seed "${BASE_SEED}" \
  --overwrite
