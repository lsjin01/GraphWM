#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
ROOT="${GWM_ROOT}"
DP_ROOT="${DIFFUSION_POLICY_ROOT}"
PYTHON_BIN="${GWM_PYTHON}"
CHECKPOINT="${1:-${ROOT}/outputs/init_checkpoints/robocasa365_human300/latest.ckpt}"
OUTPUT_ROOT="${2:-${ROOT}/outputs/robocasa365_official_baseline_eval}"
GPU_SPEC="${3:-4:atomic_seen,5:composite_seen,6:composite_unseen}"

[[ -s "${CHECKPOINT}" ]] || { echo "missing checkpoint: ${CHECKPOINT}" >&2; exit 2; }
mkdir -p "${OUTPUT_ROOT}/logs"

export PYTHONPATH="${ROOT}/src:${ROBOCASA_ROOT}:${ROBOSUITE_ROOT}:${DP_ROOT}:${PYTHONPATH:-}"
export MPLCONFIGDIR="/tmp/graph_world_model_matplotlib"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl WANDB_MODE=disabled
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

pids=()
IFS=',' read -ra assignments <<< "${GPU_SPEC}"
for assignment in "${assignments[@]}"; do
  gpu="${assignment%%:*}"
  task_set="${assignment#*:}"
  log="${OUTPUT_ROOT}/logs/${task_set}.log"
  (
    cd "${DP_ROOT}"
    case "${task_set}" in
      atomic_seen) expected=18 ;;
      composite_seen|composite_unseen) expected=16 ;;
      *) echo "unknown official task set: ${task_set}" >&2; exit 2 ;;
    esac

    # eval_robocasa skips tasks that already have eval_log.json. If a worker
    # exits unexpectedly, restart it until every task in the split is done.
    # This makes long official evaluations resumable without repeating work.
    while true; do
      completed="$(find "${OUTPUT_ROOT}/${task_set}" -mindepth 2 -maxdepth 2 -name eval_log.json -type f 2>/dev/null | wc -l)"
      if [[ "${completed}" -ge "${expected}" ]]; then
        echo "[$(date -Is)] ${task_set} complete: ${completed}/${expected}"
        break
      fi
      echo "[$(date -Is)] ${task_set} starting/resuming: ${completed}/${expected}"
      set +e
      CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" eval_robocasa.py \
        --checkpoint "${CHECKPOINT}" \
        --output_dir "${OUTPUT_ROOT}/${task_set}" \
        --device cuda:0 \
        --task_set "${task_set}" \
        --num_rollouts 50 \
        --num_envs 5 \
        --split pretrain \
        --base_seed 100000
      rc=$?
      set -e
      [[ "${rc}" -eq 0 ]] || echo "[$(date -Is)] ${task_set} worker exited rc=${rc}; retrying in 30s"
      sleep 30
    done
  ) >>"${log}" 2>&1 &
  pids+=("$!")
  echo "started ${task_set} on GPU ${gpu}: pid=${pids[-1]} log=${log}"
done

status=0
for pid in "${pids[@]}"; do
  wait "${pid}" || status=$?
done
exit "${status}"
