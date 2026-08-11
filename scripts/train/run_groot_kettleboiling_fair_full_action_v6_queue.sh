#!/usr/bin/env bash
set -euo pipefail

ROOT="/dataset/GraphWM"
LANE="${1:?usage: $0 a|b}"
EXPECTED_STEPS=26760
BASE_MODEL="${ROOT}/checkpoints/robocasa365_gr00t_n1_5"
MODEL_ROOT="${ROOT}/outputs/groot_fair_full_action_v6/KettleBoiling"
LOG_ROOT="${ROOT}/outputs/groot_fair_full_action_v6_queue/${LANE}"

case "${LANE}" in
  a)
    GPUS="4,5"
    SPECS=(
      "r1_residual_symbolic|symbolic_relational|residual|0.0|0.1"
      "r3_residual_relative|relative_relational|residual|0.5|0.1"
      "v4_action_residual_relative_event|relative_event|action_residual|0.0|0.1"
    )
    ;;
  b)
    GPUS="6,7"
    SPECS=(
      "r2_residual_symbolic_dropout|symbolic_relational|residual|0.5|0.1"
      "r4_residual_relative_event|relative_event|residual|0.5|0.1"
    )
    ;;
  *) echo "unknown lane: ${LANE}" >&2; exit 2 ;;
esac

mkdir -p "${MODEL_ROOT}" "${LOG_ROOT}"
exec 9>"${LOG_ROOT}/queue.lock"
flock -n 9 || { echo "lane ${LANE} already running"; exit 0; }
echo $$ >"${LOG_ROOT}/queue.pid"

status() { echo "[$(date -Is)] $*" | tee -a "${LOG_ROOT}/status.log"; }

wait_pair() {
  local stable=0 idle memory util gpu
  while (( stable < 3 )); do
    idle=1
    IFS=, read -ra gpu_list <<<"${GPUS}"
    for gpu in "${gpu_list[@]}"; do
      read -r memory util < <(nvidia-smi -i "${gpu}" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ' | tr ',' ' ')
      if (( memory > 4096 || util > 20 )); then idle=0; fi
    done
    if (( idle )); then stable=$((stable + 1)); else stable=0; fi
    if (( stable < 3 )); then sleep 30; fi
  done
}

verify_model() {
  local output="$1" variant="$2" fusion="$3" dropout="$4"
  [[ -f "${output}/model.safetensors.index.json" && -f "${output}/trainer_state.json" && -f "${output}/config.json" ]] || return 1
  grep -q '"global_step": 26760' "${output}/trainer_state.json" || return 1
  grep -q "\"graph_input_variant\": \"${variant}\"" "${output}/config.json" || return 1
  grep -q "\"graph_fusion_mode\": \"${fusion}\"" "${output}/config.json" || return 1
  grep -q 'trainable_params=1,' "${output}/train.log" || return 1
  grep -q 'freeze_base_model=False' "${output}/train.log" || return 1
}

for spec in "${SPECS[@]}"; do
  IFS='|' read -r name variant fusion dropout max_scale <<<"${spec}"
  output="${MODEL_ROOT}/${name}/seed_17"
  if verify_model "${output}" "${variant}" "${fusion}" "${dropout}" 2>/dev/null; then
    status "already complete: ${name}"
    continue
  fi
  completed=0
  for attempt in 1 2 3; do
    wait_pair
    status "starting fair full-action ${name}; GPUs=${GPUS}; attempt=${attempt}"
    if env \
      GRAPH_INPUT_VARIANT="${variant}" \
      GRAPH_FUSION_MODE="${fusion}" \
      GRAPH_DROPOUT_PROBABILITY="${dropout}" \
      ACTION_RESIDUAL_MAX_SCALE="${max_scale}" \
      FREEZE_BASE_MODEL=0 LORA_RANK=0 SAVE_FINAL_ONLY=1 \
      GROOT_BASE_MODEL="${BASE_MODEL}" GROOT_OUTPUT_DIR="${output}" \
      LEARNING_RATE=3e-5 \
      bash "${ROOT}/scripts/train/run_groot_oracle_current.sh" KettleBoiling "${GPUS}" 64 "${EXPECTED_STEPS}" \
      >>"${LOG_ROOT}/${name}.launcher.log" 2>&1 && \
      verify_model "${output}" "${variant}" "${fusion}" "${dropout}"; then
      status "completed: ${name}"
      completed=1
      break
    fi
    status "failed: ${name}; attempt=${attempt}; retry in 120 seconds"
    sleep 120
  done
  (( completed == 1 )) || { status "permanent failure: ${name}"; exit 3; }
done

status "lane ${LANE} training complete"
touch "${LOG_ROOT}/training.complete"
