#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TRAIN_ROOT="$ROOT/outputs/groot_preparecoffee_oracle_feasibility/concat8_fair_seed17_15ep"
OUT="$ROOT/outputs/groot_preparecoffee_oracle_feasibility/concat8_fair_seed17_15ep/evaluation"
VIZ="$ROOT/viz/groot_preparecoffee_concat8_fair"
PYTHON="$ROOT/third_party/Isaac-GR00T/.venv/bin/python"
ORACLE="$TRAIN_ROOT/oracle_current_concat8/checkpoint-8190"
BASELINE="$TRAIN_ROOT/baseline/checkpoint-8190"
mkdir -p "$OUT" "$VIZ"
pids=()

for gpu in 0 1 2 3 4 5 6 7; do
  seeds=()
  for seed in $(seq 900000 900049); do
    if (( (seed - 900000) % 8 == gpu )); then
      seeds+=("$seed")
    fi
  done
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    export MUJOCO_GL=egl
    export PYOPENGL_PLATFORM=egl
    # GR00T's training venv contains NumPy 2.4, while RoboCasa 1.0.1 pins
    # NumPy 2.2.5. This local overlay changes only evaluation processes.
    export PYTHONPATH="$ROOT/runtime/eval_numpy_2_2_5:$ROOT/src:$ROOT/third_party/Isaac-GR00T${PYTHONPATH:+:$PYTHONPATH}"
    "$PYTHON" "$ROOT/scripts/eval/evaluate_groot_preparecoffee_concat8.py" \
      --model-path "$ORACLE" --condition oracle_current \
      --output-dir "$OUT/oracle_current/gpu$gpu" --seeds "${seeds[@]}" \
      >"$OUT/oracle_current_gpu${gpu}.log" 2>&1
    "$PYTHON" "$ROOT/scripts/eval/evaluate_groot_preparecoffee_concat8.py" \
      --model-path "$BASELINE" --condition baseline \
      --output-dir "$OUT/baseline/gpu$gpu" --seeds "${seeds[@]}" \
      >"$OUT/baseline_gpu${gpu}.log" 2>&1
  ) &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
"$PYTHON" "$ROOT/scripts/eval/aggregate_groot_preparecoffee_concat8.py" \
  --root "$OUT" --viz-dir "$VIZ" | tee "$OUT/aggregate.log"
exit "$failed"
