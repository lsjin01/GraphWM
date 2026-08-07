#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOG_DIR="${ROOT}/outputs/kettleboiling_human300_fair/logs"
mkdir -p "${LOG_DIR}"

# Identical seed, initialization, data, optimizer, and 15-epoch budget.
# Only current-vs-future graph source differs; both expose 25 graph tokens.
"${ROOT}/scripts/train/run_kettleboiling_graph_token_fair.sh" \
  current 4,5,6,7 17 48 15 \
  "${ROOT}/outputs/init_checkpoints/robocasa365_human300/latest.ckpt" 25 \
  2>&1 | tee "${LOG_DIR}/graph_token_current_tokens25_seed17.log"

"${ROOT}/scripts/train/run_kettleboiling_graph_token_fair.sh" \
  future 4,5,6,7 17 48 15 \
  "${ROOT}/outputs/init_checkpoints/robocasa365_human300/latest.ckpt" 25 \
  2>&1 | tee "${LOG_DIR}/graph_token_future_tokens25_seed17.log"

# Evaluate both 25-token checkpoints with the same 50 seeds after training.
"${ROOT}/scripts/eval/run_kettleboiling_25token_fair_eval.sh"
