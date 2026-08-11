# Training and Evaluation Runbook

이 문서는 재현 가능한 실행 명령의 기준 문서다. 모든 명령은 Git commit,
dataset split, seed, GPU, output directory를 실험 manifest에 함께 기록한다.

## 1. 환경과 저장소

```bash
export FID_ROOT=/data1/miplab/sjLee/future_inverse_dynamics
export ROBOCASA365_DATA_ROOT=/data1/miplab/sjLee/robocasa365
export RESEARCH_ROOT="$FID_ROOT"
export ROBOCASA_ROOT="$ROBOCASA365_DATA_ROOT"
export DP_ROOT=$RESEARCH_ROOT/robocasa_graph/diffusion_policy
export DP_PYTHON=/data1/miplab/sjLee/envs/graphmem/bin/python

cd "$RESEARCH_ROOT"
git submodule update --init --recursive
python -m pip install -e '.[calvin,robocasa-data,graphworld,dev]'
fid-project validate
```

RoboCasa 학습은 `$DP_ROOT`, CALVIN 실험은 `$RESEARCH_ROOT`에서 실행한다.

## 2. RoboCasa365 핵심 비교

현재 사전학습 checkpoint는 512차원, decoder 12층, condition 4층,
224×224 crop으로 학습됐다. finetuning config의 축소 기본값을 그대로 쓰면
shape mismatch가 발생하므로 다음 공통 override를 유지한다.

```bash
COMMON="policy.n_emb=512 policy.n_layer=12 policy.n_cond_layers=4 policy.crop_shape=[224,224]"
TRAIN="training.num_epochs=25 training.max_train_steps=500 training.checkpoint_every=5 training.val_every=5 training.rollout_every=1000 training.sample_every=5 training.resume=false"
```

### Baseline

```bash
cd "$RESEARCH_ROOT"
CUDA_VISIBLE_DEVICES=4 fid-project train-robocasa -- \
  --config-name=train_diffusion_transformer_hybrid_workspace \
  task=robocasa/ft_composite_seen_baseline \
  $COMMON $TRAIN logging.mode=offline \
  hydra.run.dir=data/outputs/dp_seen_baseline_seed42
```

### Graph + world model

```bash
cd "$RESEARCH_ROOT"
CUDA_VISIBLE_DEVICES=5 fid-project train-robocasa -- \
  --config-name=train_diffusion_transformer_hybrid_workspace \
  task=robocasa/ft_composite_seen_baseline \
  $COMMON $TRAIN logging.mode=offline \
  policy.graph_conditioning.enabled=true \
  policy.graph_conditioning.mode=plan \
  policy.graph_conditioning.use_world_model=true \
  task.dataset.graph_plan_root="$ROBOCASA_ROOT/step_labels" \
  task.dataset.scene_graph_root="$ROBOCASA_ROOT/gt_labels_v2" \
  task.checkpoint_strict=false \
  hydra.run.dir=data/outputs/dp_seen_task_scene_graphworld_seed42
```

W&B API key가 없는 서버에서는 환경변수만 믿지 말고 반드시
`logging.mode=offline`을 Hydra override로 전달한다. config의 `mode: online`이
환경변수보다 우선할 수 있기 때문이다.

## 3. Ablation

GraphWorld 명령에서 다음 항목만 변경하고 나머지 조건은 고정한다.

```text
graph-only:  policy.graph_conditioning.use_world_model=false
world-only:  policy.graph_conditioning.use_graph_residual=false
zero:        policy.graph_conditioning.mode=zero
shuffle:     policy.graph_conditioning.mode=shuffle_nodes
```

각 방법은 별도 output directory와 동일 seed를 사용한다. 유망한 비교를 먼저
seed 42로 검증한 뒤 seed 0, 1, 2 전체 실험을 수행한다.

## 4. Flow Matching

데이터, pretrained transformer, observation encoder와 GraphWorld conditioner는
Diffusion 실험과 공유한다. 별도 policy 복사본 없이 config가
`policy.generation_method=flow_matching`을 선택한다.

```bash
cd "$RESEARCH_ROOT"
CUDA_VISIBLE_DEVICES=5 fid-project train-robocasa -- \
  --config-name=train_flow_matching_transformer_hybrid_workspace \
  task=robocasa/ft_composite_seen_baseline \
  $COMMON $TRAIN logging.mode=offline \
  policy.graph_conditioning.enabled=true \
  policy.graph_conditioning.mode=plan \
  policy.graph_conditioning.use_world_model=true \
  task.dataset.graph_plan_root="$ROBOCASA_ROOT/step_labels" \
  task.dataset.scene_graph_root="$ROBOCASA_ROOT/gt_labels_v2" \
  task.checkpoint_strict=false \
  hydra.run.dir=data/outputs/fm_seen_task_scene_graphworld_seed42
```

기본 FM 경로는 `x_t=(1-t)x_noise+t*x_action`, 학습 target은
`x_action-x_noise`이며, 평가는 10-step Euler solver를 사용한다. 실험에서는
`train_flow_matching_loss`와 `train_graph_future_loss`를 확인한다.

## 5. 학습 점검

학습 시작 직후 다음을 확인한다.

```bash
ps -eo pid,etime,cmd | rg 'train.py --config-name=train_diffusion_transformer_hybrid_workspace'
nvidia-smi -i 4,5
```

필수 점검 항목:

- pretrained model weights만 복원되고 optimizer/epoch/global step은 초기화됨
- `train_diffusion_loss`가 유한하고 감소 경향을 보임
- GraphWorld에서 `train_graph_future_loss`가 기록됨
- graph node projection, future predictor, residual gate에 gradient가 존재함
- output directory가 방법과 seed별로 분리됨

## 6. 폐루프 평가

학습 loss만으로 성능을 주장하지 않는다. checkpoint마다 동일 task와 rollout
seed를 사용해 baseline과 제안 방법을 paired comparison한다.

평가 결과는 다음 필드를 포함한 JSON으로 보존한다.

```text
method, commit, checkpoint, split, task, rollout_seed,
success, completed_stage, failure_type, simulator_error
```

최종 집계는 task macro success, episode micro success, Wilson 95% CI,
paired win/loss/tie를 포함한다. evaluator 사용법은
`robocasa_graph/evaluation/README.md`를 따른다.

## 7. CALVIN 진단 실험

```bash
cd "$RESEARCH_ROOT"
ROOT=/data1/miplab/sjLee/calvin_debug_dataset \
OUT=outputs/calvin_id_h8 \
MAX_WINDOWS=4096 BATCH_SIZE=32 EPOCHS=10 \
scripts/run_h8_direct_vs_oracle.sh
```

CALVIN의 기존 결과는 pipeline 진단용이다. grouped split, 고정 pretrained
encoder, 3개 seed와 폐루프 평가를 통과하기 전에는 논문 주 결과로 사용하지
않는다.

## 7. 산출물 위치

```text
future_inverse_dynamics/outputs/                       CALVIN 실행 결과
future_inverse_dynamics/robocasa_graph/artifacts/      graph 연구 산출물
future_inverse_dynamics/robocasa_graph/diffusion_policy/data/outputs/  DP finetuning 결과
future_inverse_dynamics/robocasa_graph/diffusion_policy/wandb/         offline W&B 기록
future_inverse_dynamics/paper/                         논문과 체크리스트
```
