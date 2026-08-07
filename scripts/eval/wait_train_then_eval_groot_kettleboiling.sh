#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TRAIN_ROOT="${ROOT}/outputs/groot_oracle_current/KettleBoiling/seed_17"
BASELINE_ROOT="${ROOT}/outputs/groot_baseline/KettleBoiling/seed_17"
QUEUE_LOG="${TRAIN_ROOT}/evaluation_queue.log"
EXPECTED_STEPS=26760
RETRY_STEPS=89200
exec 9>"${TRAIN_ROOT}/evaluation_queue.lock"
if ! flock -n 9; then
  echo "evaluation watcher is already running"
  exit 0
fi

echo "[$(date -Is)] waiting for ${EXPECTED_STEPS}-step final model" >>"${QUEUE_LOG}"
while true; do
  if [[ -f "${TRAIN_ROOT}/model.safetensors.index.json" && -f "${TRAIN_ROOT}/trainer_state.json" ]]; then
    step="$(${ROOT}/.conda/graphwm/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["global_step"])' "${TRAIN_ROOT}/trainer_state.json")"
    if [[ "${step}" -eq "${EXPECTED_STEPS}" ]]; then
      break
    fi
  fi
  if ! pgrep -f 'run_groot_oracle_current.sh KettleBoiling 6,7 64 26760' >/dev/null; then
    echo "[$(date -Is)] training stopped before final model" >>"${QUEUE_LOG}"
    exit 2
  fi
  sleep 60
done
echo "[$(date -Is)] starting matched no-graph baseline training" >>"${QUEUE_LOG}"
mkdir -p "${BASELINE_ROOT}"
bash "${ROOT}/scripts/train/run_groot_kettleboiling_baseline.sh" 6,7 64 "${EXPECTED_STEPS}" \
  >"${BASELINE_ROOT}/launcher.log" 2>&1
if [[ ! -f "${BASELINE_ROOT}/model.safetensors.index.json" || ! -f "${BASELINE_ROOT}/trainer_state.json" ]]; then
  echo "[$(date -Is)] baseline final model is incomplete" >>"${QUEUE_LOG}"
  exit 3
fi
baseline_step="$(${ROOT}/.conda/graphwm/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["global_step"])' "${BASELINE_ROOT}/trainer_state.json")"
if [[ "${baseline_step}" -ne "${EXPECTED_STEPS}" ]]; then
  echo "[$(date -Is)] baseline stopped at step ${baseline_step}" >>"${QUEUE_LOG}"
  exit 4
fi
echo "[$(date -Is)] baseline complete; starting paired 50+50 rollout evaluation" >>"${QUEUE_LOG}"
bash "${ROOT}/scripts/eval/run_groot_kettleboiling_oracle_eval.sh" >>"${QUEUE_LOG}" 2>&1
echo "[$(date -Is)] paired evaluation completed" >>"${QUEUE_LOG}"

SUMMARY="${ROOT}/outputs/groot_kettleboiling_fair_evaluation/seed_17/summary.json"
retry="$(${ROOT}/.conda/graphwm/bin/python -c '
import json, sys
summary = json.load(open(sys.argv[1]))
rates = {name: float(item["success_rate"]) for name, item in summary["models"].items()}
print("yes" if any(rate <= 0.0 for rate in rates.values()) else "no")
print(rates, file=sys.stderr)
' "${SUMMARY}" 2>>"${QUEUE_LOG}")"
if [[ "${retry}" != yes ]]; then
  echo "[$(date -Is)] both models have non-zero SR; 50-epoch retry not needed" >>"${QUEUE_LOG}"
  exit 0
fi

GRAPH_50="${ROOT}/outputs/groot_oracle_current/KettleBoiling/seed_17_50ep"
BASELINE_50="${ROOT}/outputs/groot_baseline/KettleBoiling/seed_17_50ep"
EVAL_50="${ROOT}/outputs/groot_kettleboiling_fair_evaluation/seed_17_50ep"
VIZ_50="${ROOT}/viz/groot_kettleboiling_fair_50ep"
echo "[$(date -Is)] zero SR detected; starting oracle 50-epoch retraining" >>"${QUEUE_LOG}"
GROOT_OUTPUT_DIR="${GRAPH_50}" bash "${ROOT}/scripts/train/run_groot_oracle_current.sh" \
  KettleBoiling 6,7 64 "${RETRY_STEPS}" >"${TRAIN_ROOT}/oracle_50ep_launcher.log" 2>&1
echo "[$(date -Is)] oracle 50-epoch complete; starting matched baseline" >>"${QUEUE_LOG}"
GROOT_OUTPUT_DIR="${BASELINE_50}" bash "${ROOT}/scripts/train/run_groot_kettleboiling_baseline.sh" \
  6,7 64 "${RETRY_STEPS}" >"${TRAIN_ROOT}/baseline_50ep_launcher.log" 2>&1

for model_root in "${GRAPH_50}" "${BASELINE_50}"; do
  if [[ ! -f "${model_root}/model.safetensors.index.json" || ! -f "${model_root}/trainer_state.json" ]]; then
    echo "[$(date -Is)] incomplete 50-epoch model: ${model_root}" >>"${QUEUE_LOG}"
    exit 5
  fi
  final_step="$(${ROOT}/.conda/graphwm/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["global_step"])' "${model_root}/trainer_state.json")"
  if [[ "${final_step}" -ne "${RETRY_STEPS}" ]]; then
    echo "[$(date -Is)] wrong final step ${final_step}: ${model_root}" >>"${QUEUE_LOG}"
    exit 6
  fi
done
echo "[$(date -Is)] starting paired 50-epoch evaluation" >>"${QUEUE_LOG}"
ORACLE_MODEL="${GRAPH_50}" BASELINE_MODEL="${BASELINE_50}" \
EVAL_OUT="${EVAL_50}" VIZ_DIR="${VIZ_50}" \
  bash "${ROOT}/scripts/eval/run_groot_kettleboiling_oracle_eval.sh" >>"${QUEUE_LOG}" 2>&1
echo "[$(date -Is)] paired 50-epoch evaluation completed" >>"${QUEUE_LOG}"
