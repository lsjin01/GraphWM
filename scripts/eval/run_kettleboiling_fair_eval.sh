#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
ROOT="${GWM_ROOT}"
OUT="${ROOT}/outputs/experiments/kettleboiling/fair_50_seed17_runtime"
EVAL="${ROOT}/scripts/eval/eval_kettleboiling_diffusion.sh"
mkdir -p "${OUT}/logs"

MODELS=(baseline graph_token_current graph_token_future)
COUNTS=(13 13 12 12)
SEEDS=(910000 910013 910026 910038)
for model in "${MODELS[@]}"; do
  checkpoint="${ROOT}/outputs/kettleboiling_human300_fair/${model}/seed_17/checkpoints/latest.ckpt"
  pids=()
  for gpu in 0 1 2 3; do
    shard="${OUT}/${model}/shard_${gpu}"
    "${EVAL}" "${checkpoint}" "${shard}" "${gpu}" \
      "${COUNTS[$gpu]}" "${SEEDS[$gpu]}" 4 \
      >"${OUT}/logs/${model}_gpu${gpu}.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "${pid}"; done
done

"${GWM_PYTHON}" \
  "${ROOT}/scripts/eval/summarize_kettleboiling_fair_eval.py" "${OUT}"
