#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
PROJECT_ROOT="${GWM_ROOT}"
DP_ROOT="${DIFFUSION_POLICY_ROOT}"
DATA_ROOT="${ROBOCASA_DATA_ROOT}"
PYTHON_BIN="${GWM_PYTHON}"
GPUS="${1:-4,5,6}"
SEED="${2:-17}"
PER_GPU_BATCH="${3:-64}"
EPOCHS="${4:-15}"
INIT_CKPT="${5:-${PROJECT_ROOT}/outputs/init_checkpoints/robocasa365_human300/latest.ckpt}"
RESUME="${6:-false}"

IFS=',' read -r -a GPU_ARRAY <<< "${GPUS}"
NUM_PROCESSES="${#GPU_ARRAY[@]}"
PORT="$((31600 + SEED % 500))"
OUTPUT="${PROJECT_ROOT}/outputs/kettleboiling_human300_fair/baseline/seed_${SEED}"

cd "${DP_ROOT}"
export CUDA_VISIBLE_DEVICES="${GPUS}"
export ROBOCASA365_DATA_ROOT="${DATA_ROOT}"
export ROBOCASA_DATASET_BASE="${DATA_ROOT}/raw_datasets"
export LEROBOT_DECODED_CACHE_ROOT="${PROJECT_ROOT}/outputs/decoded_frame_cache/KettleBoiling/20250814"
export PYTHONPATH="${PROJECT_ROOT}/src:${DATA_ROOT}/code/robocasa:${DATA_ROOT}/code/robosuite:${DP_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE=disabled
export WANDB_SILENT=true
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HYDRA_FULL_ERROR=1
export MPLCONFIGDIR="/tmp/graph_world_model_matplotlib"

exec "${PYTHON_BIN}" -m accelerate.commands.launch \
  --multi_gpu \
  --num_processes "${NUM_PROCESSES}" \
  --num_machines 1 \
  --mixed_precision no \
  --main_process_port "${PORT}" \
  train.py \
  --config-name=train_diffusion_transformer_hybrid_workspace \
  task=robocasa/kettleboiling_single \
  exp_name="kettleboiling_baseline_fair_seed${SEED}" \
  training.device=cuda:0 \
  training.seed="${SEED}" \
  training.resume="${RESUME}" \
  training.num_epochs="${EPOCHS}" \
  training.max_train_steps=500 \
  training.rollout_every=1000 \
  training.checkpoint_every=5 \
  logging.mode=disabled \
  dataloader.batch_size="${PER_GPU_BATCH}" \
  dataloader.num_workers=12 \
  dataloader.persistent_workers=true \
  +dataloader.prefetch_factor=4 \
  val_dataloader.batch_size="${PER_GPU_BATCH}" \
  policy.vision_backbone=resnet18 \
  'policy.crop_shape=[224,224]' \
  policy.n_layer=12 \
  policy.n_cond_layers=4 \
  policy.n_head=8 \
  policy.n_emb=512 \
  +task.ckpt_path="${INIT_CKPT}" \
  +task.initialize_model_only=true \
  +task.checkpoint_strict=false \
  task.env_runner.n_test=50 \
  task.env_runner.test_start_seed=910000 \
  task.env_runner.env_kwargs.obj_instance_split=test \
  'task.env_runner.env_kwargs.layout_and_style_ids=[[9,9],[10,10]]' \
  hydra.run.dir="${OUTPUT}"
