#!/usr/bin/env bash
set -euo pipefail

ROOT="/dataset/GraphWM"
MODEL_ROOT="${ROOT}/outputs/groot_fair_full_action_v6/KettleBoiling"
OUT="${ROOT}/outputs/groot_kettleboiling_fair_full_action_v6_eval_100/seed_17"
VIZ="${ROOT}/viz/groot_kettleboiling_fair_full_action_v6_100"
PYTHON="${ROOT}/.conda/graphwm/bin/python"
GPUS=(6 7)
SHARDS=6
MODELS=(
  r1_residual_symbolic
  r2_residual_symbolic_dropout
  r3_residual_relative
  r4_residual_relative_event
  v4_action_residual_relative_event
)

mkdir -p "${OUT}/baseline/gpu_reused" "${VIZ}"
exec 8>"${OUT}/queue.lock"
flock 8
[[ -f "${OUT}/evaluation.complete" ]] && exit 0
cp "${ROOT}/outputs/groot_kettleboiling_token_ablation_eval_100/seed_17/baseline/gpu1_reused/results.json" \
  "${OUT}/baseline/gpu_reused/results.json"
status() { echo "[$(date -Is)] $*" | tee -a "${OUT}/status.log"; }

for lane in a b; do
  while [[ ! -f "${ROOT}/outputs/groot_fair_full_action_v6_queue/${lane}/training.complete" ]]; do
    sleep 60
  done
done

wait_gpu_pair() {
  local stable=0 idle gpu memory util
  while (( stable < 3 )); do
    idle=1
    for gpu in "${GPUS[@]}"; do
      read -r memory util < <(nvidia-smi -i "${gpu}" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ' | tr ',' ' ')
      if (( memory > 8192 || util > 20 )); then idle=0; fi
    done
    if (( idle )); then stable=$((stable + 1)); else stable=0; fi
    if (( stable < 3 )); then sleep 30; fi
  done
}

for name in "${MODELS[@]}"; do
  wait_gpu_pair
  status "starting ${name}: paired seeds 910000-910099, GPUs 6,7, ${SHARDS} shards"
  pids=()
  failed=0
  for shard in $(seq 0 $((SHARDS - 1))); do
    gpu="${GPUS[$((shard % ${#GPUS[@]}))]}"
    seeds=()
    for seed in $(seq 910000 910099); do
      if (( (seed - 910000) % SHARDS == shard )); then seeds+=("${seed}"); fi
    done
    (
      export CUDA_VISIBLE_DEVICES="${gpu}" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
      data_root="${ROBOCASA_DATA_ROOT:-/dataset/robocasa365}"
      export PYTHONPATH="${ROOT}/runtime/eval_numpy_2_2_5:${ROOT}/src:${ROOT}/third_party/Isaac-GR00T:${data_root}/code/robocasa:${data_root}/code/robosuite${PYTHONPATH:+:${PYTHONPATH}}"
      shard_out="${OUT}/${name}/gpu${gpu}_shard${shard}"
      mkdir -p "${shard_out}"
      for attempt in 1 2 3; do
        if "${PYTHON}" "${ROOT}/scripts/eval/evaluate_groot_preparecoffee_concat8.py" \
          --task KettleBoiling --model-path "${MODEL_ROOT}/${name}/seed_17" \
          --condition oracle_current --split target --resume --no-videos --cpu-threads 2 \
          --output-dir "${shard_out}" --seeds "${seeds[@]}" \
          >>"${OUT}/${name}/gpu${gpu}_shard${shard}.log" 2>&1; then exit 0; fi
        sleep 60
      done
      exit 1
    ) &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "${pid}" || failed=1; done
  (( failed == 0 )) || { status "evaluation failed: ${name}"; exit 4; }
  status "evaluation complete: ${name}"
done

"${PYTHON}" "${ROOT}/scripts/eval/aggregate_groot_oracle.py" \
  --root "${OUT}" --viz-dir "${VIZ}" --task KettleBoiling --expected-rollouts 100 \
  --models baseline "${MODELS[@]}" | tee "${OUT}/aggregate.log"
touch "${OUT}/evaluation.complete"
status "all fair full-action evaluations complete"
