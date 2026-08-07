#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ORACLE_MODEL="${ORACLE_MODEL:-${ROOT}/outputs/groot_oracle_current/KettleBoiling/seed_17}"
BASELINE_MODEL="${BASELINE_MODEL:-${ROOT}/outputs/groot_baseline/KettleBoiling/seed_17}"
OUT="${EVAL_OUT:-${ROOT}/outputs/groot_kettleboiling_fair_evaluation/seed_17}"
VIZ="${VIZ_DIR:-${ROOT}/viz/groot_kettleboiling_fair}"
PYTHON="${ROOT}/.conda/graphwm/bin/python"
GPUS="${GPUS:-6,7}"
IFS=',' read -r -a GPU_ARRAY <<<"${GPUS}"
mkdir -p "${OUT}" "${VIZ}"
pids=()

for rank in "${!GPU_ARRAY[@]}"; do
  gpu="${GPU_ARRAY[$rank]}"
  seeds=()
  for seed in $(seq 910000 910049); do
    if (( (seed - 910000) % ${#GPU_ARRAY[@]} == rank )); then
      seeds+=("${seed}")
    fi
  done
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
    data_root="${ROBOCASA_DATA_ROOT:-/dataset/robocasa365}"
    export PYTHONPATH="${ROOT}/runtime/eval_numpy_2_2_5:${ROOT}/src:${ROOT}/third_party/Isaac-GR00T:${data_root}/code/robocasa:${data_root}/code/robosuite${PYTHONPATH:+:${PYTHONPATH}}"
    for condition in oracle_current baseline; do
      if [[ "${condition}" == oracle_current ]]; then
        model="${ORACLE_MODEL}"
      else
        model="${BASELINE_MODEL}"
      fi
      mkdir -p "${OUT}/${condition}"
      "${PYTHON}" "${ROOT}/scripts/eval/evaluate_groot_preparecoffee_concat8.py" \
        --task KettleBoiling --model-path "${model}" \
        --condition "${condition}" --split target \
        --output-dir "${OUT}/${condition}/gpu${gpu}" --seeds "${seeds[@]}" \
        >"${OUT}/${condition}/gpu${gpu}.log" 2>&1
    done
  ) &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  wait "${pid}" || failed=1
done
if ((failed)); then
  echo "one or more paired evaluation shards failed" >&2
  exit 1
fi
"${PYTHON}" "${ROOT}/scripts/eval/aggregate_groot_oracle.py" \
  --root "${OUT}" --viz-dir "${VIZ}" --task KettleBoiling \
  --expected-rollouts 50 | tee "${OUT}/aggregate.log"
