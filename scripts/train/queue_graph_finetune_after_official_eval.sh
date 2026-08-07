#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EVAL_PID="${1:?usage: $0 EVAL_PID [GPUS] [SEED]}"
GPUS="${2:-4,5,6}"
SEED="${3:-17}"
EVAL_ROOT="${ROOT}/outputs/robocasa365_official_baseline_eval"
STATE_DIR="${ROOT}/outputs/robocasa365_graph_finetune/queue"
LOG="${STATE_DIR}/queue.log"
mkdir -p "${STATE_DIR}"

exec > >(tee -a "${LOG}") 2>&1
echo "[$(date -Is)] waiting for official baseline evaluation pid=${EVAL_PID}"
while kill -0 "${EVAL_PID}" 2>/dev/null; do sleep 30; done

completed="$(find "${EVAL_ROOT}" -name eval_log.json -type f | wc -l)"
if [[ "${completed}" -ne 50 ]]; then
  echo "[$(date -Is)] STOP: evaluation ended with ${completed}/50 result files"
  touch "${STATE_DIR}/BLOCKED_EVAL_INCOMPLETE"
  exit 4
fi
touch "${STATE_DIR}/BASELINE_EVAL_COMPLETE"
echo "[$(date -Is)] baseline evaluation complete: 50/50"

# The full trainer independently enforces 300 cache directories and a
# pretraining-only frame index. It will not fall back to target-task data.
echo "[$(date -Is)] starting fair Human300 current-graph fine-tuning"
"${ROOT}/scripts/train/run_robocasa365_graph_finetune.sh" \
  current "${GPUS}" full "${SEED}"
touch "${STATE_DIR}/CURRENT_TRAIN_COMPLETE"
echo "[$(date -Is)] current-graph fine-tuning complete"
