#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
source "${ROOT}/scripts/lib/paths.sh"

DATA_ROOT="${ROBOCASA_DATA_ROOT}"
DATASET="${DATA_ROOT}/raw_datasets/v1.0/target/composite/KettleBoiling/20250814/lerobot"
ROBOCASA_ROOT="${DATA_ROOT}/code/robocasa"
PYTHON="${GROOT_PYTHON:-${GROOT_ROOT}/.venv/bin/python}"
TRAIN="${ROOT}/scripts/train/train_groot_preparecoffee_oracle_feasibility.py"
BASE_MODEL="${ROOT}/checkpoints/robocasa365_gr00t_n1_5/gr00t_n1-5/multitask_learning/checkpoint-120000"

RAW_ROOT="${ROOT}/outputs/robocasa_render/KettleBoiling/sim_gt"
GRAPH_ROOT="${ROOT}/outputs/graph_gt/KettleBoiling"
GRAPH_CACHE="${ROOT}/graph_cache/groot_oracle/KettleBoiling"
DECODED_CACHE="${DATA_ROOT}/decoded_cache/KettleBoiling"
RUN_ROOT="${ROOT}/outputs/groot_kettleboiling_8gpu_fair/seed_17_15ep"
BASELINE_OUT="${RUN_ROOT}/baseline"
CURRENT_OUT="${RUN_ROOT}/oracle_current_concat8"
EVAL_OUT="${RUN_ROOT}/evaluation"
VIZ_OUT="${ROOT}/viz/groot_kettleboiling_8gpu_fair"

GPUS="0,1,2,3,4,5,6,7"
PER_GPU_BATCH=64
GLOBAL_BATCH=512
DATASET_FRAMES=228349
STEPS_PER_EPOCH=446
EPOCHS=15
MAX_STEPS=6690
SAVE_STEPS=446
SEED=17

mkdir -p "${RAW_ROOT}" "${GRAPH_ROOT}" "${GRAPH_CACHE}" "${DECODED_CACHE}" \
  "${BASELINE_OUT}" "${CURRENT_OUT}" "${EVAL_OUT}" "${VIZ_OUT}"
STATUS="${RUN_ROOT}/status.log"
exec > >(tee -a "${RUN_ROOT}/pipeline.log") 2>&1

echo "[$(date -Is)] pipeline start"
echo "FAIR_CONFIG seed=${SEED} gpus=${GPUS} per_gpu_batch=${PER_GPU_BATCH} global_batch=${GLOBAL_BATCH} dataset_frames=${DATASET_FRAMES} steps_per_epoch=${STEPS_PER_EPOCH} epochs=${EPOCHS} max_steps=${MAX_STEPS}"

# Reconstruct privileged simulator snapshots. Existing complete files are reused.
echo "[$(date -Is)] [1/7] simulator GT replay" | tee -a "${STATUS}"
export PYTHONPATH="${ROOT}/runtime/eval_numpy_2_2_5:${ROBOCASA_ROOT}:${DATA_ROOT}/code/robosuite:${ROOT}/src:${ROOT}/third_party/Isaac-GR00T"
export DATASET RAW_ROOT ROBOCASA_ROOT PYTHON ROOT
find "${DATASET}/extras" -mindepth 1 -maxdepth 1 -type d -name 'episode_*' -printf '%f\n' \
  | sort \
  | xargs -P 8 -I{} bash -c '
      episode=${1#episode_}
      episode=$((10#${episode}))
      output="${RAW_ROOT}/${1}.json.gz"
      if [[ -s "${output}" ]]; then exit 0; fi
      "${PYTHON}" "${ROOT}/scripts/graph/replay_robocasa_episode.py" \
        --dataset "${DATASET}" --episode "${episode}" --output "${output}" \
        --backend none --robocasa-root "${ROBOCASA_ROOT}" \
        >"${RAW_ROOT}/${1}.replay.log" 2>&1
    ' _ {}

echo "[$(date -Is)] [2/7] hierarchical scene-task graph GT" | tee -a "${STATUS}"
"${PYTHON}" "${ROOT}/scripts/graph/build_kettleboiling_graph_gt.py" \
  --raw-root "${RAW_ROOT}" --dataset "${DATASET}" --output-root "${GRAPH_ROOT}" --workers 16

echo "[$(date -Is)] [3/7] compact oracle graph tensors" | tee -a "${STATUS}"
"${PYTHON}" "${ROOT}/scripts/cache/build_groot_oracle_graph_cache.py" \
  --graph-root "${GRAPH_ROOT}" --output-root "${GRAPH_CACHE}"

# Exact uint8 frames avoid MP4 decode contention during 8-GPU training.
echo "[$(date -Is)] [4/7] decoded RGB cache" | tee -a "${STATUS}"
pids=()
for shard in $(seq 0 7); do
  "${PYTHON}" "${ROOT}/scripts/data/build_lerobot_decoded_cache.py" \
    --dataset "${DATASET}" --output "${DECODED_CACHE}" \
    --num-shards 8 --shard-id "${shard}" \
    >"${RUN_ROOT}/decoded_cache_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "${pid}"; done

"${PYTHON}" "${ROOT}/scripts/cache/preflight_groot_oracle_cache.py" \
  --task KettleBoiling --dataset "${DATASET}" --graph-root "${GRAPH_ROOT}" \
  --graph-cache-root "${GRAPH_CACHE}" --decoded-cache-root "${DECODED_CACHE}" \
  | tee "${RUN_ROOT}/cache_preflight.json"

export CUDA_VISIBLE_DEVICES="${GPUS}"
export PYTHONPATH="${ROOT}/src:${ROOT}/third_party/Isaac-GR00T"
export HF_HOME="${ROOT}/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON=(
  --dataset-path "${DATASET}"
  --decoded-cache-root "${DECODED_CACHE}"
  --base-model-path "${BASE_MODEL}"
  --batch-size "${PER_GPU_BATCH}"
  --max-steps "${MAX_STEPS}"
  --save-steps "${SAVE_STEPS}"
  --workers 8
  --seed "${SEED}"
)

echo "[$(date -Is)] [5/7] baseline training" | tee -a "${STATUS}"
"${PYTHON}" -m torch.distributed.run --standalone --nproc_per_node=8 \
  "${TRAIN}" --condition baseline --output-dir "${BASELINE_OUT}" \
  "${COMMON[@]}" >"${BASELINE_OUT}/train.log" 2>&1

echo "[$(date -Is)] [6/7] oracle-current concat-8 training" | tee -a "${STATUS}"
"${PYTHON}" -m torch.distributed.run --standalone --nproc_per_node=8 \
  "${TRAIN}" --condition oracle_current --graph-root "${GRAPH_ROOT}" \
  --graph-cache-root "${GRAPH_CACHE}" --output-dir "${CURRENT_OUT}" \
  "${COMMON[@]}" >"${CURRENT_OUT}/train.log" 2>&1

for model_root in "${BASELINE_OUT}" "${CURRENT_OUT}"; do
  test -f "${model_root}/model.safetensors.index.json"
  actual_steps="$("${PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["global_step"])' "${model_root}/trainer_state.json")"
  [[ "${actual_steps}" -eq "${MAX_STEPS}" ]] || { echo "wrong final step ${actual_steps}: ${model_root}"; exit 3; }
done

echo "[$(date -Is)] [7/7] paired 50-seed closed-loop evaluation" | tee -a "${STATUS}"
ORACLE_MODEL="${CURRENT_OUT}" BASELINE_MODEL="${BASELINE_OUT}" \
EVAL_OUT="${EVAL_OUT}" VIZ_DIR="${VIZ_OUT}" GPUS="${GPUS}" \
ROBOCASA_DATA_ROOT="${DATA_ROOT}" \
  bash "${ROOT}/scripts/eval/run_groot_kettleboiling_oracle_eval.sh"

echo "[$(date -Is)] COMPLETE summary=${EVAL_OUT}/summary.json" | tee -a "${STATUS}"
