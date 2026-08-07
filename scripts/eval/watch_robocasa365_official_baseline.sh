#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WATCH_PID="${1:?usage: $0 PID}"
OUT="${ROOT}/outputs/robocasa365_official_baseline_eval"
LOG="${OUT}/logs/watchdog.log"

exec >>"${LOG}" 2>&1
echo "[$(date -Is)] watching pid=${WATCH_PID}"
while kill -0 "${WATCH_PID}" 2>/dev/null; do
  sleep 30
done

completed="$(find "${OUT}" -name eval_log.json -type f | wc -l)"
if [[ "${completed}" -ge 50 ]]; then
  echo "[$(date -Is)] evaluation complete (${completed}/50); no restart needed"
  exit 0
fi

echo "[$(date -Is)] evaluation stopped at ${completed}/50; resuming"
exec "${ROOT}/scripts/eval/run_robocasa365_official_baseline.sh" \
  "${ROOT}/outputs/init_checkpoints/robocasa365_human300/latest.ckpt" \
  "${OUT}" \
  "4:atomic_seen,5:composite_seen,6:composite_unseen"
