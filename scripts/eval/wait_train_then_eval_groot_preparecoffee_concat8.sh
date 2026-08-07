#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TRAIN_ROOT="$ROOT/outputs/groot_preparecoffee_oracle_feasibility/concat8_fair_seed17_15ep"
STATUS="$TRAIN_ROOT/status.log"
QUEUE_LOG="$TRAIN_ROOT/evaluation_queue.log"
exec 9>"$TRAIN_ROOT/evaluation_queue.lock"
if ! flock -n 9; then
  echo "evaluation watcher is already running"
  exit 0
fi

echo "[$(date -Is)] waiting for fair-pair training" >>"$QUEUE_LOG"
while ! grep -q "fair pair training completed" "$STATUS" 2>/dev/null; do
  sleep 30
done
for checkpoint in \
  "$TRAIN_ROOT/oracle_current_concat8/checkpoint-8190" \
  "$TRAIN_ROOT/baseline/checkpoint-8190"; do
  if [[ ! -f "$checkpoint/model.safetensors.index.json" ]]; then
    echo "[$(date -Is)] missing final checkpoint: $checkpoint" >>"$QUEUE_LOG"
    exit 2
  fi
done
echo "[$(date -Is)] starting paired evaluation" >>"$QUEUE_LOG"
bash "$ROOT/scripts/eval/run_groot_preparecoffee_concat8_fair_eval.sh" >>"$QUEUE_LOG" 2>&1
echo "[$(date -Is)] evaluation and visualization completed" >>"$QUEUE_LOG"
