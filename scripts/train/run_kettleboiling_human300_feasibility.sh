#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GPUS="${1:-4,5,6}"
SEED="${2:-17}"
BATCH="${3:-64}"
EPOCHS="${4:-15}"
INIT="${ROOT}/outputs/init_checkpoints/robocasa365_human300/latest.ckpt"
LOG_ROOT="${ROOT}/outputs/kettleboiling_human300_fair/launcher_logs"

[[ -s "${INIT}" ]] || { echo "Missing Human300 checkpoint: ${INIT}" >&2; exit 1; }
mkdir -p "${LOG_ROOT}"

"${ROOT}/scripts/train/run_kettleboiling_baseline_fair.sh" \
  "${GPUS}" "${SEED}" "${BATCH}" "${EPOCHS}" "${INIT}" false \
  2>&1 | tee "${LOG_ROOT}/baseline.log"

"${ROOT}/scripts/train/run_kettleboiling_graph_token_fair.sh" \
  current "${GPUS}" "${SEED}" "${BATCH}" "${EPOCHS}" "${INIT}" \
  2>&1 | tee "${LOG_ROOT}/current.log"

"${ROOT}/scripts/train/run_kettleboiling_graph_token_fair.sh" \
  future "${GPUS}" "${SEED}" "${BATCH}" "${EPOCHS}" "${INIT}" \
  2>&1 | tee "${LOG_ROOT}/future.log"
