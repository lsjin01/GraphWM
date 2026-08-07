#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
PROJECT_ROOT="${GWM_ROOT}"
PYTHON_BIN="${GWM_PYTHON}"
SOURCE_CKPT="${PREPARECOFFEE_INIT_CKPT:-${GWM_OUTPUT_ROOT}/init_checkpoints/preparecoffee_token_compatible.ckpt}"
SEED=17
GLOBAL_BATCH=64
EPOCHS=15
GPUS="4,5,6"
BASELINE_CKPT="${PROJECT_ROOT}/outputs/diffusion_policy/baseline_fair/seed_${SEED}/checkpoints/latest.ckpt"
GRAPH_CKPT="${PROJECT_ROOT}/outputs/diffusion_policy/gt_graph_fair/seed_${SEED}/checkpoints/latest.ckpt"
EVAL_ROOT="${PROJECT_ROOT}/outputs/experiments/preparecoffee/fair_ablation_seed${SEED}"

verify_checkpoint() {
  local checkpoint="$1"
  local label="$2"
  "${PYTHON_BIN}" - "${checkpoint}" "${EPOCHS}" "${label}" <<'PY'
import dill
import sys
import torch

path, expected, label = sys.argv[1], int(sys.argv[2]), sys.argv[3]
payload = torch.load(path, map_location="cpu", pickle_module=dill)
epoch = dill.loads(payload["pickles"]["epoch"])
step = dill.loads(payload["pickles"]["global_step"])
print(f"{label}: epoch={epoch}, global_step={step}")
if epoch != expected:
    raise SystemExit(f"expected epoch {expected}, found {epoch}")
PY
}

evaluate_three_gpus() {
  local checkpoint="$1"
  local output_root="$2"
  mkdir -p "${output_root}"
  "${PROJECT_ROOT}/scripts/eval/eval_preparecoffee_diffusion.sh" \
    "${checkpoint}" "${output_root}/gpu4" 4 5 900000 1 &
  local pid4=$!
  "${PROJECT_ROOT}/scripts/eval/eval_preparecoffee_diffusion.sh" \
    "${checkpoint}" "${output_root}/gpu5" 5 5 900005 1 &
  local pid5=$!
  "${PROJECT_ROOT}/scripts/eval/eval_preparecoffee_diffusion.sh" \
    "${checkpoint}" "${output_root}/gpu6" 6 5 900010 1 &
  local pid6=$!
  local status=0
  wait "${pid4}" || status=1
  wait "${pid5}" || status=1
  wait "${pid6}" || status=1
  return "${status}"
}

aggregate_successes() {
  local output_root="$1"
  "${PYTHON_BIN}" - "${output_root}" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
rewards = {}
for path in sorted(root.glob("gpu*/PrepareCoffee/eval_log.json")):
    record = json.loads(path.read_text())
    for key, value in record.items():
        if key.startswith("test/sim_max_reward_"):
            rewards[key.rsplit("_", 1)[-1]] = float(value)
if len(rewards) != 15:
    raise SystemExit(f"expected 15 distinct rollout results, found {len(rewards)}")
successes = sum(value > 0 for value in rewards.values())
summary = {"successes": successes, "rollouts": 15, "success_rate": successes / 15}
(root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(successes)
PY
}

echo "[1/4] Training fair baseline from shared model-only initialization"
"${PROJECT_ROOT}/scripts/train/run_preparecoffee_diffusion_ablation.sh" \
  baseline_fair "${GPUS}" "${SEED}" "${GLOBAL_BATCH}" "${EPOCHS}" "${SOURCE_CKPT}"
verify_checkpoint "${BASELINE_CKPT}" baseline_fair

echo "[2/4] Evaluating fair baseline on seeds 900000-900014"
evaluate_three_gpus "${BASELINE_CKPT}" "${EVAL_ROOT}/baseline_fair"
baseline_successes="$(aggregate_successes "${EVAL_ROOT}/baseline_fair")"
if [[ "${baseline_successes}" -eq 0 ]]; then
  echo "Baseline SR is 0/15; graph training is intentionally not started." >&2
  exit 3
fi

echo "[3/4] Training graph model with graph conditioning as the only difference"
"${PROJECT_ROOT}/scripts/train/run_preparecoffee_diffusion_ablation.sh" \
  gt_graph_fair "${GPUS}" "${SEED}" "${GLOBAL_BATCH}" "${EPOCHS}" "${SOURCE_CKPT}"
verify_checkpoint "${GRAPH_CKPT}" gt_graph_fair

echo "[4/4] Evaluating graph model on the identical seeds"
evaluate_three_gpus "${GRAPH_CKPT}" "${EVAL_ROOT}/gt_graph_fair"
graph_successes="$(aggregate_successes "${EVAL_ROOT}/gt_graph_fair")"
echo "Fair ablation complete: baseline=${baseline_successes}/15 graph=${graph_successes}/15"
