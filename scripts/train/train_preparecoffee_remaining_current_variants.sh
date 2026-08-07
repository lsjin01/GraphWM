#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
PROJECT_ROOT="${GWM_ROOT}"
SOURCE_CKPT="${PREPARECOFFEE_INIT_CKPT:-${GWM_OUTPUT_ROOT}/init_checkpoints/preparecoffee_token_compatible.ckpt}"
TOKEN_INIT="${PROJECT_ROOT}/outputs/init_checkpoints/preparecoffee_token_compatible.ckpt"
GPUS="${1:-4,5,6}"
SEED="${2:-17}"
BATCH="${3:-64}"
EPOCHS="${4:-15}"

"${PROJECT_ROOT}/scripts/train/run_preparecoffee_diffusion_ablation.sh" \
  gt_graph_open_residual_fair "${GPUS}" "${SEED}" "${BATCH}" "${EPOCHS}" "${SOURCE_CKPT}"
"${PROJECT_ROOT}/scripts/train/run_preparecoffee_diffusion_ablation.sh" \
  gt_graph_open_residual_token_fair "${GPUS}" "${SEED}" "${BATCH}" "${EPOCHS}" "${TOKEN_INIT}"

"${PROJECT_ROOT}/scripts/eval/eval_preparecoffee_current_graph_variants.sh" "${SEED}"
