#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
ROOT="${GWM_ROOT}"
DP_ROOT="${DIFFUSION_POLICY_ROOT}"
PYTHON_BIN="${GWM_PYTHON}"
OUT_ROOT="${1:-${ROOT}/viz/model_rollouts}"
GPU_CSV="${2:-4,5,6,7}"
CASE_FILTER="${GWM_CASE_FILTER:-}"
if [[ "${OUT_ROOT}" != /* ]]; then
  OUT_ROOT="${ROOT}/${OUT_ROOT}"
fi

IFS=',' read -r -a GPUS <<< "${GPU_CSV}"
if [[ "${#GPUS[@]}" -eq 0 ]]; then
  echo "No GPUs supplied" >&2
  exit 2
fi

mkdir -p "${OUT_ROOT}/logs" "${OUT_ROOT}/raw"

export MPLCONFIGDIR="/tmp/graph_world_model_matplotlib"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WANDB_MODE=disabled
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export GWM_VIZ_TRACE=1

# task|model|outcome|seed|expected_success|checkpoint
CASES=(
  "PrepareCoffee|baseline|success|900039|1|outputs/diffusion_policy/baseline_fair/seed_17/checkpoints/latest.ckpt"
  "PrepareCoffee|baseline|failure|900000|0|outputs/diffusion_policy/baseline_fair/seed_17/checkpoints/latest.ckpt"
  "PrepareCoffee|current|success|900006|1|outputs/diffusion_policy/gt_graph_token_fair/seed_17/checkpoints/latest.ckpt"
  "PrepareCoffee|current|failure|900001|0|outputs/diffusion_policy/gt_graph_token_fair/seed_17/checkpoints/latest.ckpt"
  "PrepareCoffee|future|success|900002|1|outputs/diffusion_policy/predicted_goal_graph_token_fair_bs192/seed_17/checkpoints/latest.ckpt"
  "PrepareCoffee|future|failure|900003|0|outputs/diffusion_policy/predicted_goal_graph_token_fair_bs192/seed_17/checkpoints/latest.ckpt"
  "KettleBoiling|baseline|success|910002|1|outputs/kettleboiling_human300_fair/baseline/seed_17/checkpoints/latest.ckpt"
  "KettleBoiling|baseline|failure|910001|0|outputs/kettleboiling_human300_fair/baseline/seed_17/checkpoints/latest.ckpt"
  "KettleBoiling|current|success|910007|1|outputs/kettleboiling_human300_fair/graph_token_current_tokens25/seed_17/checkpoints/latest.ckpt"
  "KettleBoiling|current|failure|910000|0|outputs/kettleboiling_human300_fair/graph_token_current_tokens25/seed_17/checkpoints/latest.ckpt"
  "KettleBoiling|future|success|910025|1|outputs/kettleboiling_human300_fair/graph_token_future_tokens25/seed_17/checkpoints/latest.ckpt"
  "KettleBoiling|future|failure|910000|0|outputs/kettleboiling_human300_fair/graph_token_future_tokens25/seed_17/checkpoints/latest.ckpt"
)
if [[ -n "${GWM_CUSTOM_CASES:-}" ]]; then
  IFS=';' read -r -a CASES <<< "${GWM_CUSTOM_CASES}"
fi

run_case() {
  local spec="$1" gpu="$2"
  IFS='|' read -r task model outcome seed expected ckpt_rel <<< "${spec}"
  local ckpt="${ROOT}/${ckpt_rel}"
  local raw="${OUT_ROOT}/raw/${task}/${model}_${outcome}_seed${seed}"
  local trace="${raw}/${task}/traces/seed_${seed}.npz"
  local template="${ROOT}/outputs/independent_wm_cache_all/${task}/episode_000000.npz"
  local video="${OUT_ROOT}/${task}/${model}_${outcome}_seed${seed}.mp4"
  local log="${OUT_ROOT}/logs/${task}_${model}_${outcome}_seed${seed}.log"
  local eval_root="${DP_ROOT}"
  if [[ "${task}" == "PrepareCoffee" ]]; then
    eval_root="${LEGACY_DP_ROOT}"
    # This is the exact eight-slot schema used by the PrepareCoffee policy,
    # unlike the later independent-WM cache.
    template="${ROOT}/outputs/diffusion_graph_cache/PrepareCoffee/episode_000000.npz"
  fi

  mkdir -p "$(dirname "${video}")" "${raw}"
  {
    echo "[$(date -Is)] START task=${task} model=${model} outcome=${outcome} seed=${seed} gpu=${gpu}"
    cd "${eval_root}"
    CUDA_VISIBLE_DEVICES="${gpu}" \
    PYTHONPATH="${ROOT}/src:${ROBOCASA_ROOT}:${ROBOSUITE_ROOT}:${eval_root}:${PYTHONPATH:-}" \
    ROBOCASA_RUNTIME_GRAPH_TEMPLATE="${template}" \
    "${PYTHON_BIN}" eval_robocasa.py \
      --checkpoint "${ckpt}" \
      --output_dir "${raw}" \
      --device cuda:0 \
      --task_set "${task}" \
      --num_rollouts 1 \
      --num_envs 1 \
      --split none \
      --base_seed "${seed}" \
      --overwrite

    "${PYTHON_BIN}" - "${trace}" "${expected}" "${model}" <<'PY'
import sys
import numpy as np
path, expected, model = sys.argv[1], int(sys.argv[2]), sys.argv[3]
with np.load(path, allow_pickle=False) as data:
    actual = int(np.asarray(data["success"]).reshape(-1)[0])
    keys = set(data.files)
    tokens = np.asarray(data["graph_tokens"]) if "graph_tokens" in keys else None
if actual != expected:
    raise SystemExit(f"Outcome mismatch: expected={expected}, actual={actual}, trace={path}")
if model == "baseline":
    forbidden = {"graph_tokens", "gwm_scene_nodes", "future_scene_nodes"} & keys
    if forbidden:
        raise SystemExit(
            f"Baseline trace unexpectedly contains graph policy input: {sorted(forbidden)}")
else:
    required = {"graph_tokens", "gwm_scene_nodes"}
    if model == "future":
        required.add("future_scene_nodes")
    missing = required - keys
    if missing:
        raise SystemExit(
            f"Trace is missing actual evaluation graph input: {sorted(missing)}")
    if tokens.ndim < 3 or tokens.shape[0] == 0 or tokens.shape[-1] == 0:
        raise SystemExit(f"Invalid graph-token trace shape: {tokens.shape}")
print(f"Outcome verified: {actual}")
print(f"Actual policy graph input verified: model={model}, keys={sorted(keys)}")
PY

    cd "${ROOT}"
    "${PYTHON_BIN}" viz/render_model_rollout_graph.py \
      --trace "${trace}" \
      --graph-template "${template}" \
      --task "${task}" \
      --model "${model}" \
      --seed "${seed}" \
      --fps 5 \
      --data-root "${ROBOCASA_DATA_ROOT}/raw_datasets/v1.0/target/composite" \
      --task-plan-root "${ROBOCASA_DATA_ROOT}/step_labels" \
      --output "${video}"
    echo "[$(date -Is)] DONE ${video}"
  } >"${log}" 2>&1
}

declare -a PIDS=()
declare -a LABELS=()
failed=0
SELECTED=()
for spec in "${CASES[@]}"; do
  if [[ -z "${CASE_FILTER}" || "${spec}" == *"${CASE_FILTER}"* ]]; then
    SELECTED+=("${spec}")
  fi
done

for i in "${!SELECTED[@]}"; do
  gpu="${GPUS[$((i % ${#GPUS[@]}))]}"
  run_case "${SELECTED[$i]}" "${gpu}" &
  PIDS+=("$!")
  LABELS+=("${SELECTED[$i]}")

  if (( ${#PIDS[@]} == ${#GPUS[@]} || i == ${#SELECTED[@]} - 1 )); then
    for j in "${!PIDS[@]}"; do
      if ! wait "${PIDS[$j]}"; then
        echo "FAILED: ${LABELS[$j]}" >&2
        failed=1
      fi
    done
    PIDS=()
    LABELS=()
  fi
done

"${PYTHON_BIN}" - "${OUT_ROOT}" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
videos = sorted(str(p.relative_to(root)) for p in root.glob("*/*.mp4"))
manifest = {"count": len(videos), "videos": videos}
(root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
PY

exit "${failed}"
