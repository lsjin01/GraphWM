#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
ROOT="${GWM_ROOT}"
PYTHON_BIN="${GWM_PYTHON}"
CURRENT_CKPT="${ROOT}/outputs/diffusion_policy/gt_graph_token_fair/seed_17/checkpoints/latest.ckpt"
FUTURE_CKPT="${ROOT}/outputs/diffusion_policy/predicted_goal_graph_token_fair_bs192/seed_17/checkpoints/latest.ckpt"
OUT="${ROOT}/outputs/experiments/preparecoffee/current_vs_future_seed17_50_rerun"

run_shard() {
  local ckpt="$1" out="$2" gpu="$3" count="$4" seed="$5"
  "${ROOT}/scripts/eval/eval_preparecoffee_diffusion.sh" \
    "${ckpt}" "${out}/gpu${gpu}" "${gpu}" "${count}" "${seed}" 1
}

mkdir -p "${OUT}/current" "${OUT}/future"
run_shard "${CURRENT_CKPT}" "${OUT}/current" 4 25 900000 & p1=$!
run_shard "${CURRENT_CKPT}" "${OUT}/current" 5 25 900025 & p2=$!
run_shard "${FUTURE_CKPT}" "${OUT}/future" 6 25 900000 & p3=$!
run_shard "${FUTURE_CKPT}" "${OUT}/future" 7 25 900025 & p4=$!

status=0
for pid in "${p1}" "${p2}" "${p3}" "${p4}"; do
  wait "${pid}" || status=1
done
[[ "${status}" -eq 0 ]] || exit "${status}"

"${PYTHON_BIN}" - "${OUT}" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
summary = {
    "protocol": "paired PrepareCoffee closed-loop evaluation",
    "seeds": [900000, 900049],
    "rollouts_per_model": 50,
    "models": {},
}
for name in ("current", "future"):
    rewards = {}
    for path in sorted((root / name).glob("gpu*/PrepareCoffee/eval_log.json")):
        for key, value in json.loads(path.read_text()).items():
            if key.startswith("test/sim_max_reward_"):
                rewards[int(key.rsplit("_", 1)[-1])] = float(value)
    if len(rewards) != 50:
        raise SystemExit(f"{name}: expected 50 results, found {len(rewards)}")
    successes = {seed: reward > 0 for seed, reward in sorted(rewards.items())}
    summary["models"][name] = {
        "successes": sum(successes.values()),
        "rollouts": 50,
        "success_rate": sum(successes.values()) / 50,
        "success_by_seed": successes,
    }
(root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
