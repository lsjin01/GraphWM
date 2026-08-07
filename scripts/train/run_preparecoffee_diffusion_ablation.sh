#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
PROJECT_ROOT="${GWM_ROOT}"
DP_ROOT="${DIFFUSION_POLICY_ROOT}"
DATA_ROOT="${ROBOCASA_DATA_ROOT}"
GRAPH_ROOT="${PROJECT_ROOT}/outputs/diffusion_graph_cache"
PYTHON_BIN="${DP_PYTHON:-${GWM_PYTHON}}"
CONDITION="${1:-}"
GPUS="${2:-4,5}"
SEED="${3:-17}"
BATCH_SIZE="${4:-128}"
NUM_EPOCHS="${5:-16}"
INIT_CHECKPOINT="${6:-}"
IFS=',' read -r -a GPU_ARRAY <<< "${GPUS}"
NUM_PROCESSES="${#GPU_ARRAY[@]}"
MAIN_PROCESS_PORT="$((29500 + SEED % 1000))"

case "${CONDITION}" in
  baseline) MODE=zero; WORLD=false; GRAPH_ENABLED=false ;;
  baseline_fair) MODE=zero; WORLD=false; GRAPH_ENABLED=false ;;
  rgb_zero_graph) MODE=zero; WORLD=false; GRAPH_ENABLED=true ;;
  shuffled_graph) MODE=shuffle_nodes; WORLD=false; GRAPH_ENABLED=true ;;
  gt_graph) MODE=plan; WORLD=false; GRAPH_ENABLED=true ;;
  gt_graph_fair) MODE=plan; WORLD=false; GRAPH_ENABLED=true ;;
  gt_graph_token_fair) MODE=plan; WORLD=false; GRAPH_ENABLED=true ;;
  gt_graph_open_residual_fair) MODE=plan; WORLD=false; GRAPH_ENABLED=true ;;
  gt_graph_open_residual_token_fair) MODE=plan; WORLD=false; GRAPH_ENABLED=true ;;
  gt_graph_world_model) MODE=plan; WORLD=true; GRAPH_ENABLED=true ;;
  gt_graph_world_model_v2) MODE=plan; WORLD=true; GRAPH_ENABLED=true ;;
  gt_graph_world_model_v3) MODE=plan; WORLD=true; GRAPH_ENABLED=true ;;
  oracle_future_residual_gate) MODE=plan; WORLD=false; GRAPH_ENABLED=true ;;
  oracle_future_graph_token) MODE=plan; WORLD=false; GRAPH_ENABLED=true ;;
  oracle_future_delta) MODE=plan; WORLD=false; GRAPH_ENABLED=true ;;
  oracle_future_residual_gate_graph_token) MODE=plan; WORLD=false; GRAPH_ENABLED=true ;;
  oracle_future_graph_token_future_delta) MODE=plan; WORLD=false; GRAPH_ENABLED=true ;;
  predicted_goal_graph_token) MODE=plan; WORLD=false; GRAPH_ENABLED=true ;;
  predicted_goal_graph_open_residual_token) MODE=plan; WORLD=false; GRAPH_ENABLED=true ;;
  predicted_goal_graph_token_fair_bs192) MODE=plan; WORLD=false; GRAPH_ENABLED=true ;;
  predicted_goal_graph_open_residual_token_fair_bs192) MODE=plan; WORLD=false; GRAPH_ENABLED=true ;;
  *)
    echo "usage: $0 {baseline|baseline_fair|rgb_zero_graph|shuffled_graph|gt_graph|gt_graph_fair|gt_graph_world_model|gt_graph_world_model_v2|gt_graph_world_model_v3} [gpu_ids] [seed] [global_batch] [epochs] [init_checkpoint]"
    echo "example (3-GPU DDP): $0 baseline 4,5,6 17 256 100"
    exit 2
    ;;
esac

ACTION_CONDITIONED=false
TWO_PASS=false
ACTION_NOISE=0.0
EVENT_WEIGHT=0.0
TOKEN_FUSION=false
ORACLE_VARIANT=""
CURRENT_FUSION_VARIANT=""
if [[ "${CONDITION}" == "gt_graph_world_model_v2" || "${CONDITION}" == "gt_graph_world_model_v3" ]]; then
  GRAPH_ROOT="${PROJECT_ROOT}/outputs/diffusion_graph_cache_h16"
  ACTION_CONDITIONED=true
  TWO_PASS=true
  ACTION_NOISE=0.15
  EVENT_WEIGHT=8.0
fi
if [[ "${CONDITION}" == "gt_graph_world_model_v3" ]]; then
  TOKEN_FUSION=true
  ACTION_NOISE=0.0
fi
if [[ "${CONDITION}" == "gt_graph_token_fair" ]]; then
  TOKEN_FUSION=true
fi
if [[ "${CONDITION}" == predicted_goal_graph_* ]]; then
  TOKEN_FUSION=true
fi
if [[ "${CONDITION}" == "gt_graph_open_residual_fair" ]]; then
  CURRENT_FUSION_VARIANT=open_residual
fi
if [[ "${CONDITION}" == "gt_graph_open_residual_token_fair" ]]; then
  CURRENT_FUSION_VARIANT=open_residual_graph_token
  TOKEN_FUSION=true
fi
case "${CONDITION}" in
  oracle_future_residual_gate) ORACLE_VARIANT=residual_gate ;;
  oracle_future_graph_token) ORACLE_VARIANT=graph_token; TOKEN_FUSION=true ;;
  oracle_future_delta) ORACLE_VARIANT=future_delta ;;
  oracle_future_residual_gate_graph_token)
    ORACLE_VARIANT=residual_gate_graph_token; TOKEN_FUSION=true ;;
  oracle_future_graph_token_future_delta)
    ORACLE_VARIANT=graph_token_future_delta; TOKEN_FUSION=true ;;
esac

# Fair ablation: graph-enabled runs use the same trainable backbone and loader
# settings as the baseline. Loader tuning changes throughput only and is shared.
FREEZE_ENCODER=false
PERSISTENT_WORKERS=true
NUM_WORKERS=16
PREFETCH_FACTOR=4

cd "${DP_ROOT}"
export CUDA_VISIBLE_DEVICES="${GPUS}"
export ROBOCASA365_DATA_ROOT="${DATA_ROOT}"
export ROBOCASA_DATASET_BASE="${DATA_ROOT}/raw_datasets"
export PYTHONPATH="${PROJECT_ROOT}/src:${ROBOCASA_ROOT}:${ROBOSUITE_ROOT}:${DP_ROOT}:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR=1
export WANDB_MODE=disabled
export WANDB_SILENT=true
export MPLCONFIGDIR="/tmp/graph_world_model_matplotlib"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# Persistent cache lives under the project (never /dev/shm). Missing entries
# transparently fall back to MP4, so an in-progress cache remains usable.
export LEROBOT_DECODED_CACHE_ROOT="${LEROBOT_DECODED_CACHE_ROOT:-${PROJECT_ROOT}/outputs/decoded_frame_cache/PrepareCoffee/20250812}"

INIT_ARGS=()
if [[ -n "${INIT_CHECKPOINT}" ]]; then
  if [[ ! -s "${INIT_CHECKPOINT}" ]]; then
    echo "initialization checkpoint not found: ${INIT_CHECKPOINT}" >&2
    exit 2
  fi
  INIT_ARGS+=(
    "+task.ckpt_path=${INIT_CHECKPOINT}"
    "+task.initialize_model_only=true"
    "+task.checkpoint_strict=false"
  )
fi

POLICY_ARGS=()
if [[ -n "${ORACLE_VARIANT}" ]]; then
  POLICY_ARGS+=(
    'policy._target_=graph_world_model.oracle_future_policy.OracleFutureDiffusionPolicy'
    "+policy.graph_conditioning.oracle_variant=${ORACLE_VARIANT}"
  )
fi
if [[ -n "${CURRENT_FUSION_VARIANT}" ]]; then
  POLICY_ARGS+=(
    'policy._target_=graph_world_model.current_graph_fusion_policy.CurrentGraphFusionDiffusionPolicy'
    "+policy.graph_conditioning.fusion_variant=${CURRENT_FUSION_VARIANT}"
  )
fi
if [[ "${CONDITION}" == predicted_goal_graph_* ]]; then
  POLICY_ARGS+=(
    'policy._target_=graph_world_model.oracle_future_policy.PredictedGoalGraphDiffusionPolicy'
    "+policy.graph_conditioning.goal_world_model_checkpoint=${PROJECT_ROOT}/outputs/goal_world_model/PrepareCoffee_seed17/best.pt"
  )
  if [[ "${CONDITION}" == *open_residual_token* ]]; then
    POLICY_ARGS+=("+policy.graph_conditioning.predicted_fusion_variant=residual_gate_graph_token")
  fi
fi

"$(gwm_python_tool accelerate)" launch \
  --multi_gpu \
  --num_processes "${NUM_PROCESSES}" \
  --num_machines 1 \
  --mixed_precision no \
  --main_process_port "${MAIN_PROCESS_PORT}" \
  train.py \
  --config-name=train_diffusion_transformer_hybrid_workspace \
  task=robocasa/preparecoffee_single \
  exp_name="preparecoffee_${CONDITION}_seed${SEED}" \
  training.device=cuda:0 \
  training.seed="${SEED}" \
  training.resume=false \
  logging.mode=disabled \
  training.num_epochs="${NUM_EPOCHS}" \
  training.max_train_steps=500 \
  training.rollout_every=1000 \
  training.checkpoint_every=5 \
  training.freeze_encoder="${FREEZE_ENCODER}" \
  dataloader.batch_size="${BATCH_SIZE}" \
  dataloader.num_workers="${NUM_WORKERS}" \
  dataloader.persistent_workers="${PERSISTENT_WORKERS}" \
  +dataloader.prefetch_factor="${PREFETCH_FACTOR}" \
  val_dataloader.batch_size="${BATCH_SIZE}" \
  policy.vision_backbone=resnet18 \
  'policy.crop_shape=[224,224]' \
  policy.n_layer=12 \
  policy.n_cond_layers=4 \
  policy.n_head=8 \
  policy.n_emb=512 \
  policy.graph_conditioning.enabled="${GRAPH_ENABLED}" \
  policy.graph_conditioning.mode="${MODE}" \
  policy.graph_conditioning.use_world_model="${WORLD}" \
  policy.graph_conditioning.scene_node_dim=32 \
  policy.graph_conditioning.max_scene_nodes=8 \
  policy.graph_conditioning.action_conditioned="${ACTION_CONDITIONED}" \
  policy.graph_conditioning.token_fusion="${TOKEN_FUSION}" \
  policy.graph_conditioning.two_pass_inference="${TWO_PASS}" \
  policy.graph_conditioning.action_context_noise="${ACTION_NOISE}" \
  policy.graph_conditioning.event_weight="${EVENT_WEIGHT}" \
  "task.dataset.dataset_paths=[${DATA_ROOT}/raw_datasets/v1.0/target/composite/PrepareCoffee/20250812/lerobot]" \
  +task.dataset.graph_plan_root="${DATA_ROOT}/step_labels" \
  +task.dataset.graph_max_nodes=24 \
  +task.dataset.scene_graph_root="${GRAPH_ROOT}" \
  +task.dataset.scene_node_dim=32 \
  task.env_runner.n_test=50 \
  task.env_runner.test_start_seed=900000 \
  task.env_runner.env_kwargs.obj_instance_split=test \
  'task.env_runner.env_kwargs.layout_and_style_ids=[[9,9],[10,10]]' \
  "hydra.run.dir=${PROJECT_ROOT}/outputs/diffusion_policy/${CONDITION}/seed_${SEED}" \
  "${POLICY_ARGS[@]}" \
  "${INIT_ARGS[@]}"
