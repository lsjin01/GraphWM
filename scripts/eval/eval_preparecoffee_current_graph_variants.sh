#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
PROJECT_ROOT="${GWM_ROOT}"
PYTHON_BIN="${GWM_PYTHON}"
SEED="${1:-17}"
EVAL_ROOT="${PROJECT_ROOT}/outputs/experiments/preparecoffee/current_graph_fusions_seed${SEED}_50"

declare -A CHECKPOINTS=(
  [graph_token]="${PROJECT_ROOT}/outputs/diffusion_policy/gt_graph_token_fair/seed_${SEED}/checkpoints/latest.ckpt"
  [open_residual]="${PROJECT_ROOT}/outputs/diffusion_policy/gt_graph_open_residual_fair/seed_${SEED}/checkpoints/latest.ckpt"
  [open_residual_graph_token]="${PROJECT_ROOT}/outputs/diffusion_policy/gt_graph_open_residual_token_fair/seed_${SEED}/checkpoints/latest.ckpt"
)

verify_checkpoint() {
  "${PYTHON_BIN}" - "$1" <<'PY'
import dill, sys, torch
p = torch.load(sys.argv[1], map_location="cpu", pickle_module=dill)
epoch = dill.loads(p["pickles"]["epoch"])
if epoch != 15:
    raise SystemExit(f"expected completed epoch 15, got {epoch}: {sys.argv[1]}")
PY
}

evaluate_50() {
  local name="$1" checkpoint="$2" output="${EVAL_ROOT}/${name}"
  verify_checkpoint "${checkpoint}"
  mkdir -p "${output}"
  "${PROJECT_ROOT}/scripts/eval/eval_preparecoffee_diffusion.sh" \
    "${checkpoint}" "${output}/gpu4" 4 17 900000 1 & local p4=$!
  "${PROJECT_ROOT}/scripts/eval/eval_preparecoffee_diffusion.sh" \
    "${checkpoint}" "${output}/gpu5" 5 17 900017 1 & local p5=$!
  "${PROJECT_ROOT}/scripts/eval/eval_preparecoffee_diffusion.sh" \
    "${checkpoint}" "${output}/gpu6" 6 16 900034 1 & local p6=$!
  local status=0
  wait "${p4}" || status=1
  wait "${p5}" || status=1
  wait "${p6}" || status=1
  return "${status}"
}

for name in graph_token open_residual open_residual_graph_token; do
  echo "Evaluating ${name} on paired seeds 900000-900049"
  evaluate_50 "${name}" "${CHECKPOINTS[$name]}"
done

"${PYTHON_BIN}" - "${EVAL_ROOT}" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
summary = {"protocol": "paired closed-loop", "seeds": [900000, 900049], "models": {}}
for model_dir in sorted(p for p in root.iterdir() if p.is_dir()):
    rewards = {}
    for path in model_dir.glob("gpu*/PrepareCoffee/eval_log.json"):
        for key, value in json.loads(path.read_text()).items():
            if key.startswith("test/sim_max_reward_"):
                rewards[int(key.rsplit("_", 1)[-1])] = float(value)
    if len(rewards) != 50:
        raise SystemExit(f"{model_dir.name}: expected 50 results, got {len(rewards)}")
    successes = {seed: value > 0 for seed, value in rewards.items()}
    summary["models"][model_dir.name] = {
        "successes": sum(successes.values()), "rollouts": 50,
        "success_rate": sum(successes.values()) / 50,
        "success_by_seed": successes,
    }
(root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps({k: v["success_rate"] for k, v in summary["models"].items()}, indent=2))
PY
