#!/usr/bin/env bash
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$PWD/scripts/lib/paths.sh"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH="$PWD/src:$PWD/third_party/Isaac-GR00T"
export HF_HOME="$PWD/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PYTHON="$PWD/third_party/Isaac-GR00T/.venv/bin/python"
TRAIN="$PWD/scripts/train/train_groot_preparecoffee_oracle_feasibility.py"
ROOT="$PWD/outputs/groot_preparecoffee_oracle_feasibility/concat8_fair_seed17_15ep"
ORACLE="$ROOT/oracle_current_concat8"
BASELINE="$ROOT/baseline"

mkdir -p "$ORACLE" "$BASELINE"

COMMON=(
  --dataset-path "$ROBOCASA_DATA_ROOT/raw_datasets/v1.0/target/composite/PrepareCoffee/20250812/lerobot"
  --decoded-cache-root "$PWD/outputs/groot_preparecoffee_decoded_cache"
  --base-model-path "$PWD/checkpoints/robocasa365_gr00t_n1_5/gr00t_n1-5/multitask_learning/checkpoint-120000"
  --batch-size 64
  --max-steps 8190
  --save-steps 546
  --workers 8
  --seed 17
)

echo "[$(date -Is)] oracle concat-8 training started" | tee "$ROOT/status.log"
"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=8 \
  "$TRAIN" \
  --condition oracle_current \
  --graph-root "$PWD/outputs/graph_gt/PrepareCoffee" \
  --graph-cache-root "$PWD/graph_cache/groot_oracle/PrepareCoffee" \
  --output-dir "$ORACLE" \
  "${COMMON[@]}" > "$ORACLE/train.log" 2>&1

echo "[$(date -Is)] oracle completed; fair baseline training started" | tee -a "$ROOT/status.log"
"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=8 \
  "$TRAIN" \
  --condition baseline \
  --output-dir "$BASELINE" \
  "${COMMON[@]}" > "$BASELINE/train.log" 2>&1

echo "[$(date -Is)] fair pair training completed" | tee -a "$ROOT/status.log"
