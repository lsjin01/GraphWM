#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
ROOT="${GWM_ROOT}"
DP_ROOT="${DIFFUSION_POLICY_ROOT}"
DATA_ROOT="${ROBOCASA_DATA_ROOT}"
PYTHON_BIN="${GWM_PYTHON}"

MODE="${1:?usage: $0 baseline|current|future [GPUS] [smoke|full] [SEED]}"
GPUS="${2:-4,5,6}"
RUN_SCOPE="${3:-smoke}"
SEED="${4:-17}"
GLOBAL_BATCH="${5:-1024}"
PROBE_STEPS="${GWM_MAX_TRAIN_STEPS:-}"
PROBE_EPOCHS="${GWM_NUM_EPOCHS:-}"
OUTPUT_SUFFIX="${GWM_OUTPUT_SUFFIX:-}"
WORKERS_PER_GPU="${GWM_WORKERS_PER_GPU:-12}"
[[ "${MODE}" == baseline || "${MODE}" == current || "${MODE}" == future ]] || { echo "invalid mode: ${MODE}" >&2; exit 2; }
[[ "${RUN_SCOPE}" == smoke || "${RUN_SCOPE}" == full ]] || { echo "invalid scope: ${RUN_SCOPE}" >&2; exit 2; }

INIT="${ROOT}/outputs/init_checkpoints/robocasa365_human300/latest.ckpt"
PRETRAIN_CACHE="${ROOT}/outputs/pretrain_human300_graph_cache"
PRETRAIN_INDEX="${ROOT}/outputs/pretrain_human300_graph_frame_index"
PRETRAIN_WM="${ROOT}/outputs/pretrain_human300_world_model/best.pt"
PRETRAIN_DECODED_CACHE="${ROOT}/outputs/pretrain_human300_decoded_cache_10pct"
SMOKE_CACHE="${ROOT}/outputs/independent_wm_cache_all/PrepareCoffee"
SMOKE_INDEX="${ROOT}/outputs/smoke/preparecoffee_graph_frame_index"
SMOKE_WM="${ROOT}/outputs/independent_world_model/robocasa_all_base_scratch100_seed17/best.pt"

[[ -s "${INIT}" ]] || { echo "missing official Human300 checkpoint: ${INIT}" >&2; exit 2; }
IFS=',' read -ra gpu_array <<< "${GPUS}"
nproc="${#gpu_array[@]}"
if (( GLOBAL_BATCH % nproc != 0 )); then
  echo "global batch ${GLOBAL_BATCH} must be divisible by ${nproc} GPUs" >&2
  exit 2
fi
port_offset=0
[[ "${MODE}" == future ]] && port_offset=1
[[ "${MODE}" == baseline ]] && port_offset=2
port="$((32700 + SEED % 200 + port_offset))"

if [[ "${RUN_SCOPE}" == full ]]; then
  # This prevents accidental target-task leakage and partial Human300 runs.
  [[ -d "${PRETRAIN_CACHE}" && -d "${PRETRAIN_INDEX}" ]] || {
    echo "pretrain300 graph cache/index is not ready" >&2; exit 3;
  }
  task_count="$(find "${PRETRAIN_CACHE}" -mindepth 1 -maxdepth 1 -type d | wc -l)"
  [[ "${task_count}" -eq 300 ]] || {
    echo "expected 300 pretrain task caches, found ${task_count}" >&2; exit 3;
  }
  if [[ "${MODE}" == future ]]; then
    [[ -s "${PRETRAIN_WM}" ]] || { echo "missing pretrain-only WM: ${PRETRAIN_WM}" >&2; exit 3; }
  fi
  graph_cache="${PRETRAIN_CACHE}"
  graph_index="${PRETRAIN_INDEX}"
  wm_checkpoint="${PRETRAIN_WM}"
  task_cfg="robocasa/pretrain_human300"
  epochs="15"
  steps="500"
  # Accelerate shards samples across ranks but does not divide the configured
  # DataLoader batch size in this workspace. Pass the per-rank batch explicitly.
  per_gpu_batch="$((GLOBAL_BATCH / nproc))"
  workers="${WORKERS_PER_GPU}"
  output="${ROOT}/outputs/robocasa365_graph_finetune/${MODE}/seed_${SEED}"
  dataset_overrides=()
else
  [[ -d "${SMOKE_CACHE}" ]] || { echo "missing smoke cache: ${SMOKE_CACHE}" >&2; exit 3; }
  if [[ ! -d "${SMOKE_INDEX}" ]]; then
    "${PYTHON_BIN}" "${ROOT}/scripts/data/build_smoke_graph_frame_index.py" \
      --labels "${DATA_ROOT}/gt_labels_v2/PrepareCoffee" \
      --graphs "${SMOKE_CACHE}" --output "${SMOKE_INDEX}"
  fi
  graph_cache="${SMOKE_CACHE}"
  graph_index="${SMOKE_INDEX}"
  wm_checkpoint="${SMOKE_WM}"
  task_cfg="robocasa/preparecoffee_single"
  epochs="1"
  steps="1"
  per_gpu_batch="3"
  workers="0"
  output="${ROOT}/outputs/smoke/robocasa365_graph_finetune_${MODE}"
  dataset_overrides=()
fi

[[ -n "${PROBE_EPOCHS}" ]] && epochs="${PROBE_EPOCHS}"
[[ -n "${PROBE_STEPS}" ]] && steps="${PROBE_STEPS}"
[[ -n "${OUTPUT_SUFFIX}" ]] && output="${output}_${OUTPUT_SUFFIX}"

[[ -d "${graph_index}" ]] || { echo "missing graph frame index: ${graph_index}" >&2; exit 3; }
[[ "${MODE}" != future || -s "${wm_checkpoint}" ]] || { echo "missing WM: ${wm_checkpoint}" >&2; exit 3; }
mkdir -p "${output}"

graph_overrides=(
  +policy.graph_conditioning.enabled=true
  +policy.graph_conditioning.mode="${MODE}"
  +policy.graph_conditioning.num_tokens=4
  +policy.graph_conditioning.scene_node_dim=521
  +policy.graph_conditioning.task_node_dim=517
  +policy.graph_conditioning.hidden_dim=256
  +policy.graph_conditioning.world_model_checkpoint="${wm_checkpoint}"
)
if [[ "${MODE}" == baseline ]]; then
  graph_overrides=(
    +policy.graph_conditioning.enabled=false
    +policy.graph_conditioning.mode=current
  )
fi

cd "${DP_ROOT}"
export CUDA_VISIBLE_DEVICES="${GPUS}"
export ROBOCASA_DATASET_BASE="${DATA_ROOT}/raw_datasets"
export ROBOCASA_GRAPH_CACHE_ROOT="${graph_cache}"
export ROBOCASA_GRAPH_FRAME_INDEX_ROOT="${graph_index}"
if [[ "${RUN_SCOPE}" == full && -d "${PRETRAIN_DECODED_CACHE}" ]]; then
  export LEROBOT_DECODED_CACHE_ROOT="${PRETRAIN_DECODED_CACHE}"
fi
export PYTHONPATH="${ROOT}/src:${DATA_ROOT}/code/robocasa:${DATA_ROOT}/code/robosuite:${DP_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE=disabled WANDB_SILENT=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HYDRA_FULL_ERROR=1
export MPLCONFIGDIR="/tmp/graph_world_model_matplotlib"

exec "${PYTHON_BIN}" -m accelerate.commands.launch \
  --multi_gpu --num_processes "${nproc}" --num_machines 1 \
  --mixed_precision no --main_process_port "${port}" \
  train.py --config-name=train_diffusion_transformer_hybrid_workspace \
  task="${task_cfg}" exp_name="robocasa365_graph_${MODE}_${RUN_SCOPE}_seed${SEED}" \
  training.device=cuda:0 training.seed="${SEED}" training.resume=false \
  training.num_epochs="${epochs}" training.max_train_steps="${steps}" \
  training.rollout_every=1000 training.checkpoint_every=1 \
  training.val_every=1000 training.sample_every=1000 logging.mode=disabled \
  dataloader.batch_size="${per_gpu_batch}" dataloader.num_workers="${workers}" \
  dataloader.persistent_workers=true val_dataloader.batch_size="${per_gpu_batch}" \
  policy.vision_backbone=resnet18 'policy.crop_shape=[224,224]' \
  policy.n_layer=12 policy.n_cond_layers=4 policy.n_head=8 policy.n_emb=512 \
  "${graph_overrides[@]}" \
  +task.ckpt_path="${INIT}" +task.initialize_model_only=true +task.checkpoint_strict=false \
  hydra.run.dir="${output}" "${dataset_overrides[@]}"
