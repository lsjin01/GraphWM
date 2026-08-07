#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
ROOT="${GWM_ROOT}"
PYTHON="${GWM_PYTHON}"
CURRENT_ROOT="${ROOT}/outputs/experiments/preparecoffee/current_graph_fusions_seed17_50"
SELECTION="${CURRENT_ROOT}/future_fusion_selection.json"
SOURCE="${ROOT}/outputs/init_checkpoints/preparecoffee_token_compatible.ckpt"

echo "Waiting for paired current combined evaluation (50/50)..."
until condition=$("${PYTHON}" "${ROOT}/scripts/eval/select_current_graph_winner.py" \
    "${CURRENT_ROOT}" --output "${SELECTION}" 2>/dev/null); do
  sleep 30
done
echo "Selected ${condition}"

# Match all completed fair current runs: 3 ranks x 64 = global batch 192,
# seed 17, 15 epochs, 500 optimizer steps per epoch, same pretrained backbone.
"${ROOT}/scripts/train/run_preparecoffee_diffusion_ablation.sh" \
  "${condition}" 4,5,6 17 64 15 "${SOURCE}"

checkpoint="${ROOT}/outputs/diffusion_policy/${condition}/seed_17/checkpoints/latest.ckpt"
eval_root="${ROOT}/outputs/experiments/preparecoffee/${condition}_seed17_50"
if [[ ! -s "${checkpoint}" ]]; then
  echo "Missing completed checkpoint: ${checkpoint}" >&2
  exit 1
fi

mkdir -p "${eval_root}"
"${ROOT}/scripts/eval/eval_preparecoffee_diffusion.sh" \
  "${checkpoint}" "${eval_root}/gpu4" 4 17 900000 1 & p4=$!
"${ROOT}/scripts/eval/eval_preparecoffee_diffusion.sh" \
  "${checkpoint}" "${eval_root}/gpu5" 5 17 900017 1 & p5=$!
"${ROOT}/scripts/eval/eval_preparecoffee_diffusion.sh" \
  "${checkpoint}" "${eval_root}/gpu6" 6 16 900034 1 & p6=$!
status=0
wait "${p4}" || status=1
wait "${p5}" || status=1
wait "${p6}" || status=1
exit "${status}"
