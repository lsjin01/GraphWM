#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CURRENT="${ROOT}/outputs/kettleboiling_human300_fair/graph_token_current_tokens25/seed_17/checkpoints/latest.ckpt"
FUTURE="${ROOT}/outputs/kettleboiling_human300_fair/graph_token_future_tokens25/seed_17/checkpoints/latest.ckpt"
LOG="${ROOT}/outputs/experiments/kettleboiling/fair_50_seed17_tokens25/auto_eval.log"
mkdir -p "$(dirname "${LOG}")"

echo "[$(date -Is)] waiting for both epoch-15 checkpoints" >>"${LOG}"
while [[ ! -s "${CURRENT}" || ! -s "${FUTURE}" ]]; do
  sleep 30
done
echo "[$(date -Is)] checkpoints ready; starting evaluation on GPUs 4,5,6,7" >>"${LOG}"
exec "${ROOT}/scripts/eval/run_kettleboiling_25token_fair_eval.sh" >>"${LOG}" 2>&1
