#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
PROJECT_ROOT="${GWM_ROOT}"
PYTHON_BIN="${GWM_PYTHON}"
SEED=17
BASELINE_CKPT="${PROJECT_ROOT}/outputs/diffusion_policy/baseline_fair/seed_${SEED}/checkpoints/latest.ckpt"
GRAPH_CKPT="${PROJECT_ROOT}/outputs/diffusion_policy/gt_graph_fair/seed_${SEED}/checkpoints/latest.ckpt"
ORIGINAL_ROOT="${PROJECT_ROOT}/outputs/experiments/preparecoffee/fair_ablation_seed${SEED}"
EXTRA_ROOT="${PROJECT_ROOT}/outputs/experiments/preparecoffee/fair_ablation_seed${SEED}_additional35"

evaluate_35() {
  local checkpoint="$1"
  local output_root="$2"
  mkdir -p "${output_root}"
  "${PROJECT_ROOT}/scripts/eval/eval_preparecoffee_diffusion.sh" \
    "${checkpoint}" "${output_root}/gpu4" 4 12 900015 1 &
  local pid4=$!
  "${PROJECT_ROOT}/scripts/eval/eval_preparecoffee_diffusion.sh" \
    "${checkpoint}" "${output_root}/gpu5" 5 12 900027 1 &
  local pid5=$!
  "${PROJECT_ROOT}/scripts/eval/eval_preparecoffee_diffusion.sh" \
    "${checkpoint}" "${output_root}/gpu6" 6 11 900039 1 &
  local pid6=$!
  local status=0
  wait "${pid4}" || status=1
  wait "${pid5}" || status=1
  wait "${pid6}" || status=1
  return "${status}"
}

aggregate() {
  "${PYTHON_BIN}" - "${ORIGINAL_ROOT}" "${EXTRA_ROOT}" <<'PY'
import json
import math
import pathlib
import sys

original, extra = map(pathlib.Path, sys.argv[1:])

def load_rewards(paths):
    rewards = {}
    for root in paths:
        for path in sorted(root.glob("gpu*/PrepareCoffee/eval_log.json")):
            record = json.loads(path.read_text())
            for key, value in record.items():
                if key.startswith("test/sim_max_reward_"):
                    rewards[int(key.rsplit("_", 1)[-1])] = int(float(value) > 0)
    return rewards

baseline = load_rewards([original / "baseline_fair", extra / "baseline_fair"])
graph = load_rewards([original / "gt_graph_fair", extra / "gt_graph_fair"])
expected = set(range(900000, 900050))
if set(baseline) != expected or set(graph) != expected:
    raise SystemExit(
        f"expected seeds 900000-900049; baseline={len(baseline)}, graph={len(graph)}"
    )

def wilson(successes, total, z=1.959963984540054):
    p = successes / total
    denom = 1 + z*z/total
    center = (p + z*z/(2*total)) / denom
    half = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / denom
    return [center-half, center+half]

def summarize(values):
    successes = sum(values.values())
    return {
        "successes": successes,
        "rollouts": len(values),
        "success_rate": successes / len(values),
        "wilson_95_ci": wilson(successes, len(values)),
    }

paired = {
    "both_success": sum(baseline[s] and graph[s] for s in expected),
    "baseline_only": sum(baseline[s] and not graph[s] for s in expected),
    "graph_only": sum(graph[s] and not baseline[s] for s in expected),
    "both_fail": sum(not baseline[s] and not graph[s] for s in expected),
}
discordant = paired["baseline_only"] + paired["graph_only"]
if discordant:
    k = max(paired["baseline_only"], paired["graph_only"])
    one_sided = sum(math.comb(discordant, i) for i in range(k, discordant + 1)) / 2**discordant
    paired["mcnemar_exact_two_sided_p"] = min(1.0, 2 * one_sided)
else:
    paired["mcnemar_exact_two_sided_p"] = 1.0

result = {
    "seed_range": [900000, 900049],
    "baseline": summarize(baseline),
    "gt_graph": summarize(graph),
    "absolute_sr_difference": sum(graph.values()) / 50 - sum(baseline.values()) / 50,
    "paired_outcomes": paired,
}
path = extra / "combined_50_summary.json"
path.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
PY
}

echo "[1/3] baseline additional seeds 900015-900049"
evaluate_35 "${BASELINE_CKPT}" "${EXTRA_ROOT}/baseline_fair"
echo "[2/3] GT graph on the identical additional seeds"
evaluate_35 "${GRAPH_CKPT}" "${EXTRA_ROOT}/gt_graph_fair"
echo "[3/3] aggregate original 15 + additional 35"
aggregate | tee "${EXTRA_ROOT}/combined_50_summary.stdout"
