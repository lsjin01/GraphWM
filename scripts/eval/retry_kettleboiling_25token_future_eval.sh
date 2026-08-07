#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
ROOT="${GWM_ROOT}"
OUT="${ROOT}/outputs/experiments/kettleboiling/fair_50_seed17_tokens25"
EVAL="${ROOT}/scripts/eval/eval_kettleboiling_diffusion.sh"
CKPT="${ROOT}/outputs/kettleboiling_human300_fair/graph_token_future_tokens25/seed_17/checkpoints/latest.ckpt"
GPUS=(4 5 6 7)
COUNTS=(13 13 12 12)
SEEDS=(910000 910013 910026 910038)
pids=()

for shard in 0 1 2 3; do
  gpu="${GPUS[$shard]}"
  "${EVAL}" "${CKPT}" "${OUT}/graph_token_future/shard_${shard}" "${gpu}" \
    "${COUNTS[$shard]}" "${SEEDS[$shard]}" 4 \
    >"${OUT}/logs/graph_token_future_gpu${gpu}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "${pid}"; done

"${GWM_PYTHON}" \
  "${ROOT}/scripts/eval/summarize_kettleboiling_fair_eval.py" "${OUT}"
