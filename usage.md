# Graph World Model Usage

이 문서는 프로젝트 설치, 데이터 준비, cache 생성, 학습과 평가 명령만 다룬다.
연구 배경과 방법론은 [paper.md](paper.md), 실험 결과는
[FEASIBILITY_STUDY.md](FEASIBILITY_STUDY.md)를 참고한다.

## 1. 경로와 환경

clone 위치와 무관하게 다음 환경변수만 지정한다.

```bash
cd /path/to/graph_world_model
export PYTHONPATH="$PWD/src:$PYTHONPATH"
export GWM_PYTHON=/path/to/your/python
export ROBOCASA_DATA_ROOT=/path/to/robocasa365
export ROBOCASA_ROOT="$ROBOCASA_DATA_ROOT/code/robocasa"
export ROBOSUITE_ROOT="$ROBOCASA_DATA_ROOT/code/robosuite"
```

유지보수되는 shell entry point는 `scripts/lib/paths.sh`에서 이 값을 읽는다.
전체 데이터 전처리 순서는
[docs/DATA_TO_EXPERIMENT_REPRODUCTION.md](docs/DATA_TO_EXPERIMENT_REPRODUCTION.md)를
참고한다.

실제 source of truth는 각 실행 script와 checkpoint에 저장된 Hydra config/args다.

## 2. 기본 검증

```bash
$GWM_PYTHON -m pytest -q

PYTHONPATH=src $GWM_PYTHON \
  -m graph_world_model.cli validate

PYTHONPATH=src $GWM_PYTHON \
  -m graph_world_model.cli smoke-train --steps 3 --device cpu
```

## 3. 최소 episode cache

```bash
PYTHONPATH=src $GWM_PYTHON \
  -m graph_world_model.cli build-cache \
  --output graph_cache \
  --task ArrangeTea \
  --max-episodes 1

PYTHONPATH=src $GWM_PYTHON \
  -m graph_world_model.cli smoke-train \
  --cache-root graph_cache \
  --steps 100 \
  --device cuda \
  --output outputs/arrange_tea_overfit.pt
```

Cache는 임시 파일에 저장한 뒤 atomic rename한다. 기존 cache는 `--overwrite`
옵션 없이는 덮어쓰지 않는다.

## 4. RoboCasa simulator replay

저장된 LeRobot episode의 MuJoCo XML/state를 복원해 simulator GT를 추출한다.
렌더링이 필요 없는 CPU smoke test:

```bash
$GWM_PYTHON scripts/graph/replay_robocasa_episode.py \
  --dataset /path/to/PrepareCoffee/lerobot \
  --episode 81 \
  --backend none \
  --max-frames 20 \
  --output outputs/cpu_smoke.json \
  --robocasa-root "$ROBOCASA_ROOT"
```

## 5. 대량 rendering

Shard manifest 생성:

```bash
$GWM_PYTHON scripts/data/prepare_robocasa_render_manifest.py \
  --dataset /path/to/PrepareCoffee/lerobot \
  --output-root outputs/robocasa_render/PrepareCoffee \
  --manifest outputs/robocasa_render/PrepareCoffee/manifest_shard_00_of_08.json \
  --backend egl \
  --num-shards 8 \
  --shard-id 0
```

실행:

```bash
$GWM_PYTHON scripts/data/run_robocasa_render_manifest.py \
  --manifest outputs/robocasa_render/PrepareCoffee/manifest_shard_00_of_08.json
```

완료된 artifact는 재실행 시 건너뛰므로 중단 후 재개할 수 있다. MP4가 필요하지
않은 학습 cache라면 해당 script/config에서 영상 저장을 비활성화하고 tensor/JSON
artifact만 유지한다.

## 6. 전체 RoboCasa independent WM

전체 composite 32-task cache 생성, coverage 검증 및 3-GPU DDP 학습:

```bash
tmux new -s robocasa_all_independent_wm \
  "cd '$PWD' && scripts/train/cache_and_train_all_robocasa_base.sh"
```

기본 학습 설정:

```text
GPU                    4,5,6
precision              FP32
epochs                 100
schedule               5-epoch warmup + cosine
per-GPU batch          512
global batch           1536
graph-mask probability 0.15
hidden size            512
transformer layers     8
graph message passing  4
parameters             31,555,603
```

결과:

```text
outputs/independent_wm_cache_all/cache_manifest.json
outputs/independent_world_model/robocasa_all_base_scratch100_seed17/best.pt
outputs/independent_world_model/robocasa_all_base_scratch100_seed17/latest.pt
outputs/independent_world_model/robocasa_all_base_scratch100_seed17/history.json
outputs/independent_world_model/robocasa_all_base_scratch100_seed17/test_metrics.json
outputs/logs/independent_robocasa_all_base/cache_validation.log
outputs/logs/independent_robocasa_all_base/train.log
```

## 7. KettleBoiling graph-token 학습

공통 launcher:

```bash
scripts/train/run_kettleboiling_graph_token_fair.sh \
  MODE GPUS SEED PER_GPU_BATCH EPOCHS INIT_CKPT TOKEN_COUNT
```

4-token current 예시:

```bash
scripts/train/run_kettleboiling_graph_token_fair.sh \
  current 4,5,6 17 64 15 \
  outputs/init_checkpoints/robocasa365_human300/latest.ckpt 4
```

4-token future 예시:

```bash
scripts/train/run_kettleboiling_graph_token_fair.sh \
  future 4,5,6 17 64 15 \
  outputs/init_checkpoints/robocasa365_human300/latest.ckpt 4
```

25-token current/future를 연속 학습하고 평가:

```bash
scripts/train/run_kettleboiling_25token_pair.sh
```

이 script의 기본값은 4 GPU × per-GPU batch 48 = global batch 192, seed 17,
15 epochs다. Current와 future는 동일 initialization과 update budget을 사용한다.

## 8. KettleBoiling 평가

Baseline/current/future 4-token 50-seed 평가:

```bash
scripts/eval/run_kettleboiling_fair_eval.sh
```

25-token current/future 50-seed 평가:

```bash
scripts/eval/run_kettleboiling_25token_fair_eval.sh
```

결과:

```text
outputs/experiments/kettleboiling/fair_50_seed17_runtime/summary.json
outputs/experiments/kettleboiling/fair_50_seed17_tokens25/summary.json
```

## 9. Open-vocabulary unseen pipeline

전체 resumable pipeline:

```bash
PYTHONPATH=src $GWM_PYTHON scripts/graph/run_unseen_pipeline.py \
  --video-root /path/to/lerobot/videos/chunk-000 \
  --episode 1 \
  --instruction \
  "Pick the mug from the cabinet, place it under the coffee machine dispenser, and press the start button." \
  --output-root outputs/unseen_pipeline \
  --actions-npz /path/to/actions_v2/PrepareCoffee/episode_000001.npz \
  --proprio-npz /path/to/gt_labels_v2/PrepareCoffee/episode_000001.npz \
  --device cuda
```

`--actions-npz`와 `--proprio-npz`는 선택 사항이다. Frame 수와 alignment가 정확히
일치해야 한다. Proprio file에서는 `proprio`만 runtime evidence로 사용하며
simulator GT `holding`, `near`, `stage`는 배포 입력으로 사용하지 않는다.

## 10. Camera-sharded perception cache

한 camera/짧은 구간 smoke test:

```bash
PYTHONPATH=src $GWM_PYTHON scripts/data/cache_grounded_sam2_episode.py \
  --video-root outputs/staged_episode_003014 \
  --episode 3014 \
  --instruction \
  "Pick the mug from the cabinet, place it under the coffee machine dispenser, and press the start button." \
  --camera robot0_eye_in_hand \
  --frame-start 241 \
  --frame-end 244 \
  --anchor-frame 242 \
  --detector IDEA-Research/grounding-dino-tiny \
  --consensus-detector IDEA-Research/grounding-dino-tiny \
  --device cpu \
  --output outputs/unseen_identity_regression/10_cpu_segment_cache.json
```

Camera별 cache 병합:

```bash
PYTHONPATH=src $GWM_PYTHON scripts/data/merge_camera_caches.py \
  --input outputs/cache_agentview_left.json \
  --input outputs/cache_agentview_right.json \
  --input outputs/cache_eye_in_hand.json \
  --output outputs/cache_all_cameras.json
```

전체 camera-sharded workflow:

```bash
PYTHONPATH=src $GWM_PYTHON scripts/data/run_camera_sharded_cache.py \
  --video-root outputs/staged_episode_003014 \
  --episode 3014 \
  --instruction \
  "Pick the mug from the cabinet, place it under the coffee machine dispenser, and press the start button." \
  --output-dir outputs/unseen_full_episode \
  --device cuda
```

`--dry-run`은 모델을 로드하지 않고 실행 계획만 기록한다. `--resume`은 완료된
stage를 재사용하며 `--force`는 유효한 기존 cache도 다시 생성한다.

## 11. Task 전환 재탐지

현재 leaf의 grounding/precondition/effect에 맞춰 detector query를 재구성하는
확장 단계:

```bash
PYTHONPATH=src $GWM_PYTHON \
  scripts/graph/redetect_task_transitions.py --help
```

이 단계는 `run_unseen_pipeline.py`의 모든 기본 실행에 자동 포함되는 것은 아니다.
Task-state 추론 후 명시적으로 연결해야 한다.

## 12. Perception 및 graph 평가

Detector 평가:

```bash
PYTHONPATH=src $GWM_PYTHON scripts/eval/evaluate_detection_ground_truth.py \
  --predictions graph_cache/PrepareCoffee/unseen_detection_eval.json \
  --annotations graph_cache/PrepareCoffee/unseen_detection_gt.json \
  --output graph_cache/PrepareCoffee/unseen_detection_metrics.json
```

Temporal part evidence:

```bash
PYTHONPATH=src $GWM_PYTHON scripts/eval/evaluate_temporal_parts.py \
  --input outputs/unseen_part_recall/tiny_clip_part_probe.json \
  --output outputs/unseen_part_recall/tiny_clip_temporal_evaluation.json
```

Graph-level 평가:

```bash
PYTHONPATH=src $GWM_PYTHON scripts/eval/evaluate_unseen_graph_ground_truth.py \
  --graph outputs/unseen_identity_regression/04_fused_task_scene_relation_consensus.json \
  --annotations configs/episode_003014_graph_gt.json \
  --output outputs/unseen_identity_regression/07_graph_gt_baseline.json
```

Self-consistency quality gate는 semantic GT precision이 아니다. 일반화 성능을
보고하려면 held-out layout의 box/mask, relation과 grounding annotation을 별도로
사용해야 한다.

## 13. 실행 전 확인 사항

1. `CUDA_VISIBLE_DEVICES`와 DDP process 수가 일치하는지 확인한다.
2. 공정 비교에서는 global batch, seed, initialization, epoch/update 수와 data
   order를 기록한다.
3. Current/future가 같은 graph-token 수인지 Hydra config에서 확인한다.
4. Evaluation model별 seed 목록이 동일한지 summary에서 확인한다.
5. Simulator GT field가 perceived-graph runtime 입력에 섞이지 않았는지 검사한다.
6. Cache manifest의 episode/frame alignment 및 split coverage 검사를 통과한 뒤
   학습한다.
7. README 수치보다 실행 script와 checkpoint saved config를 우선한다.
