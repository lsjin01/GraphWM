#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
ROOT="${GWM_ROOT}"
OUT="${ROOT}/outputs/experiments/kettleboiling/fair_50_seed17_tokens25"
EVAL="${ROOT}/scripts/eval/eval_kettleboiling_diffusion.sh"
mkdir -p "${OUT}/logs"

MODELS=(graph_token_current graph_token_future)
CKPT_DIRS=(graph_token_current_tokens25 graph_token_future_tokens25)
GPUS=(4 5 6 7)
COUNTS=(13 13 12 12)
SEEDS=(910000 910013 910026 910038)

for i in "${!MODELS[@]}"; do
  model="${MODELS[$i]}"
  checkpoint="${ROOT}/outputs/kettleboiling_human300_fair/${CKPT_DIRS[$i]}/seed_17/checkpoints/latest.ckpt"
  pids=()
  for shard in 0 1 2 3; do
    gpu="${GPUS[$shard]}"
    "${EVAL}" "${checkpoint}" "${OUT}/${model}/shard_${shard}" "${gpu}" \
      "${COUNTS[$shard]}" "${SEEDS[$shard]}" 4 \
      >"${OUT}/logs/${model}_gpu${gpu}.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "${pid}"; done
done

"${GWM_PYTHON}" \
  "${ROOT}/scripts/eval/summarize_kettleboiling_fair_eval.py" "${OUT}"
