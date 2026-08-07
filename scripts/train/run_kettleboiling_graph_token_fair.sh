#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
PROJECT_ROOT="${GWM_ROOT}"
DP_ROOT="${DIFFUSION_POLICY_ROOT}"
DATA_ROOT="${ROBOCASA_DATA_ROOT}"
PYTHON_BIN="${GWM_PYTHON}"
MODE="${1:?mode must be current or future}"
GPUS="${2:-4,5,6}"
SEED="${3:-17}"
PER_GPU_BATCH="${4:-64}"
EPOCHS="${5:-15}"
INIT_CKPT="${6:-${PROJECT_ROOT}/outputs/init_checkpoints/robocasa365_human300/latest.ckpt}"
TOKEN_COUNT="${7:-4}"
[[ "${MODE}" == "current" || "${MODE}" == "future" ]] || { echo "invalid mode: ${MODE}"; exit 2; }

IFS=',' read -r -a GPU_ARRAY <<< "${GPUS}"
NUM_PROCESSES="${#GPU_ARRAY[@]}"
PORT_OFFSET=0
[[ "${MODE}" == "future" ]] && PORT_OFFSET=1
PORT="$((31900 + SEED % 500 + PORT_OFFSET))"
if [[ "${TOKEN_COUNT}" == "4" ]]; then
  OUTPUT="${PROJECT_ROOT}/outputs/kettleboiling_human300_fair/graph_token_${MODE}/seed_${SEED}"
else
  OUTPUT="${PROJECT_ROOT}/outputs/kettleboiling_human300_fair/graph_token_${MODE}_tokens${TOKEN_COUNT}/seed_${SEED}"
fi

cd "${DP_ROOT}"
export CUDA_VISIBLE_DEVICES="${GPUS}"
export ROBOCASA365_DATA_ROOT="${DATA_ROOT}"
export ROBOCASA_DATASET_BASE="${DATA_ROOT}/raw_datasets"
export LEROBOT_DECODED_CACHE_ROOT="${PROJECT_ROOT}/outputs/decoded_frame_cache/KettleBoiling/20250814"
export ROBOCASA_GRAPH_CACHE_ROOT="${PROJECT_ROOT}/outputs/independent_wm_cache_all/KettleBoiling"
export ROBOCASA_GRAPH_FRAME_INDEX_ROOT="${PROJECT_ROOT}/outputs/kettleboiling_graph_frame_index"
export PYTHONPATH="${PROJECT_ROOT}/src:${DATA_ROOT}/code/robocasa:${DATA_ROOT}/code/robosuite:${DP_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE=disabled WANDB_SILENT=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HYDRA_FULL_ERROR=1
export MPLCONFIGDIR="/tmp/graph_world_model_matplotlib"

exec "${PYTHON_BIN}" -m accelerate.commands.launch \
  --multi_gpu --num_processes "${NUM_PROCESSES}" --num_machines 1 \
  --mixed_precision no --main_process_port "${PORT}" \
  train.py --config-name=train_diffusion_transformer_hybrid_workspace \
  task=robocasa/kettleboiling_single \
  exp_name="kettleboiling_graph_token_${MODE}_tokens${TOKEN_COUNT}_fair_seed${SEED}" \
  training.device=cuda:0 training.seed="${SEED}" training.resume=false \
  training.num_epochs="${EPOCHS}" training.max_train_steps=500 \
  training.rollout_every=1000 training.checkpoint_every=5 logging.mode=disabled \
  dataloader.batch_size="${PER_GPU_BATCH}" dataloader.num_workers=12 \
  dataloader.persistent_workers=true +dataloader.prefetch_factor=4 \
  val_dataloader.batch_size="${PER_GPU_BATCH}" \
  policy.vision_backbone=resnet18 'policy.crop_shape=[224,224]' \
  policy.n_layer=12 policy.n_cond_layers=4 policy.n_head=8 policy.n_emb=512 \
  +policy.graph_conditioning.enabled=true \
  +policy.graph_conditioning.mode="${MODE}" \
  +policy.graph_conditioning.num_tokens="${TOKEN_COUNT}" \
  +policy.graph_conditioning.scene_node_dim=521 \
  +policy.graph_conditioning.task_node_dim=517 \
  +policy.graph_conditioning.hidden_dim=256 \
  +policy.graph_conditioning.world_model_checkpoint="${PROJECT_ROOT}/outputs/independent_world_model/robocasa_all_base_scratch100_seed17/best.pt" \
  +task.ckpt_path="${INIT_CKPT}" +task.initialize_model_only=true +task.checkpoint_strict=false \
  task.env_runner.n_test=50 task.env_runner.test_start_seed=910000 \
  task.env_runner.env_kwargs.obj_instance_split=test \
  'task.env_runner.env_kwargs.layout_and_style_ids=[[9,9],[10,10]]' \
  hydra.run.dir="${OUTPUT}"
