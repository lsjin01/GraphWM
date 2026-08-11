# Graph-Conditioned World Models for Robot Control

이 저장소는 장기 로봇 조작에서 **task graph**, **scene graph**, 그리고
**graph world model**이
행동 정책의 폐루프 성공률을 높이는지 검증하는 연구 저장소다. CALVIN의
future inverse dynamics와 RoboCasa365의 graph-conditioned diffusion policy를
하나의 연구 질문 아래 관리한다.

> 핵심 주장 후보: 현재 관측만 사용하는 강한 정책보다, task graph에 현재
> scene graph를 grounding하고 미래 scene graph를 예측해 행동 조건으로 쓰는
> 정책이 장기 조작과 조합 일반화에서 낫다.

이 주장은 아직 확정된 결과가 아니다. 논문 주장은 동일 조건의 baseline,
capacity-matched control, 다중 seed 폐루프 평가를 통과한 뒤에만 채택한다.

## 벤치마크

| 벤치마크 | 연구 역할 | 전처리 | 모델·학습 |
| --- | --- | --- | --- |
| CALVIN | future representation과 inverse dynamics 검증 | `preprocess/calvin/` | `src/fid/`, `scripts/` |
| RoboCasa365 | task·scene graph conditioned diffusion policy 평가 | `preprocess/robocasa365/` | `robocasa_graph/diffusion_policy/` |

두 벤치마크는 같은 연구 질문을 공유하지만, 원본 데이터 형식과
전처리 산출물은 섞지 않는다. 각 pipeline은 벤치마크 이름의
하위 폴더에서 독립적으로 재생성한다.

## 저장소 역할

```text
future_inverse_dynamics/
├── configs/                 CALVIN 실험 설정
├── preprocess/              벤치마크별 데이터 전처리
│   ├── calvin/              window 검사·정규화·latent cache
│   └── robocasa365/         graph·feature·step label·action 생성
├── scripts/                 학습·평가 진입점
├── src/fid/                 future prediction / inverse dynamics 패키지
├── tests/                   단위·smoke test
├── robocasa_graph/          RoboCasa graph/world-model 연구 모듈
│   ├── diffusion_policy/    baseline과 GraphWorld-DP 학습·평가
│   ├── legacy/              과거 BC/GraphMemory/GraphSeer 재현 코드
│   ├── evaluation/          공식 split 폐루프 평가 도구
│   ├── visualization/       graph와 trajectory 시각화
│   └── artifacts/           checkpoint·metric·log·영상(대부분 Git 제외)
├── docs/                    설계, 실험 계획, 실행 방법
└── paper/                   논문 초안과 제출 체크리스트
```

전처리는 모델 코드와 분리한다. 공통 규칙과 벤치마크별 실행 순서는
[preprocess README](preprocess/README.md)를 따른다. `src/fid/data`는 학습 중 배치를
읽는 runtime dataset module이고, `preprocess/`는 원본 데이터를 재생성 가능한
학습 입력으로 변환하는 코드다.

대용량 데이터와 재생성 가능한 cache는 Git 저장소 밖의 벤치마크
데이터 루트에 두고, 코드·config·metric schema만 이 저장소에 보존한다.

```text
$CALVIN_DATA_ROOT/
└── training/ validation/    원본 CALVIN episode

$ROBOCASA365_DATA_ROOT/
├── target-*/ pretrain-*/    원본 LeRobot episode
├── features_v2/             DINOv2 시각 특징
├── gt_labels_v2/            현재/미래 scene graph label
├── step_labels/             task graph node·adjacency·embedding
└── actions_v2/              episode action cache
```

```text
future_inverse_dynamics/
├── robocasa_graph/diffusion_policy/  baseline 및 GraphWorld-DP (본 저장소에 통합)
└── third_party/
    ├── robocasa/                     RoboCasa Git submodule
    └── robosuite/                    robosuite Git submodule
```

## 현재 주 방법: GraphWorld 생성 정책

강한 사전학습 Diffusion Transformer에 별도의 정책 파일을 복제하지 않고
task graph grounding, scene graph reasoning, future scene graph prediction을
담당하는 `TaskGraphConditioner`를 통합한다. 클래스 이름은 기존 checkpoint와
설정 호환을 위해 유지했지만, 현재 구현은 task graph 전용 conditioner가 아니다.

```text
language + image + proprioception
              │
   ┌──────────┴───────────┐
   │                      │
task graph          current scene graph
(subtask/stage)      (robot/object/fixture + relations)
   │                      │
   └── scene-to-task grounding
              │
       future scene graph predictor
       (next node state + relation adjacency)
              │
       action generator condition
              │
          action chunk
```

- task path: 순서 dependency와 동일-subtask membership edge를 갖는 명시적
  task adjacency에서 message passing
- scene path: robot/object/fixture node와 holding/moving/near relation에서
  message passing
- grounding path: scene node가 task node를 cross-attention해 현재 장면과
  장기 계획을 결합
- world path: 결합 context로 다음 scene node state와 relation adjacency 예측
- policy path: 현재 graph context와 예측 미래 graph를 Diffusion 또는 Flow
  Matching action generator의 condition에 직접 주입
- 안정화: residual gate를 0으로 초기화해 시작 시 사전학습 정책을 보존
- world loss: 미래 node에 대한 Smooth L1과 미래 relation에 대한 BCE
- sparse label: 누락된 v2 episode는 observation graph로 대체하고 정답이 없는
  future-graph loss만 마스킹
- rollout: offline GT를 사용하지 않고 proprioception에서 scene graph를 매
  policy call마다 갱신

구현의 기준 파일은
`robocasa_graph/diffusion_policy/diffusion_policy/policy/diffusion_transformer_hybrid_image_policy.py`다.
Diffusion과 Flow Matching은 이 정책의 `generation_method` 전략으로 선택한다.
새 실험마다 정책 Python 파일을 복사하지 않고 Hydra config와 override로 생성
방법 및 graph ablation을 선택한다.

Flow Matching은 Gaussian source의 `t=0`에서 expert action의 `t=1`까지 rectified
path를 사용해 velocity field를 학습하고, 추론 시 Euler ODE 적분으로 action
chunk를 생성한다. `train_flow_matching_transformer_hybrid_workspace` 설정이 이를
활성화하며 현재 실행 중인 Diffusion 실험은 비교 baseline으로 보존한다.

## 비교 실험

모든 방법은 같은 데이터, 사전학습 checkpoint, 모델 backbone, seed, 학습
step을 사용한다.

| 이름 | task graph | scene graph | 직접 graph residual | future scene WM |
| --- | --- | --- | --- | --- |
| baseline | 없음 | 없음 | 없음 | 없음 |
| graph-only | 올바른 graph | 현재 graph | 사용 | 미사용 |
| world-only | 올바른 graph | 현재 graph | 미사용 | 사용 |
| **GraphWorld-DP** | 올바른 graph | 현재 graph | 사용 | 사용 |
| zero control | 0 node | 현재 graph | 동일 용량 | 동일 용량 |
| shuffle control | 뒤집은 task node | 현재 graph | 동일 용량 | 동일 용량 |

핵심 지표는 학습 loss가 아니라 동일 rollout seed에서 측정한 task success다.
seen/unseen task macro 성공률, episode micro 성공률, 95% 신뢰구간과 실패
유형을 함께 보고한다.

## 실험 순서

1. baseline과 완성형 task+scene GraphWorld-DP를 먼저 끝까지 학습한다.
2. checkpoint별 RoboCasa 폐루프 성공률을 비교한다.
3. graph-only, world-only, zero, shuffle ablation을 실행한다.
4. 유망한 설정만 3개 이상 seed로 반복한다.
5. 공식 composite seen/unseen 16/16 split에서 paired rollout을 수행한다.
6. CALVIN rollout-competent baseline에 같은 원리를 적용한다.
7. 검증된 결과만 `paper/graph_world_diffusion.tex`에 반영한다.

중단/진행 기준은 [실험 계획](docs/experiment_plan.md)과
[제출 체크리스트](paper/EXPERIMENT_CHECKLIST.md)에 명시한다.

## 빠른 검증

```bash
git clone --recurse-submodules <repository-url> future_inverse_dynamics
cd future_inverse_dynamics
python -m pip install -e '.[calvin,robocasa-data,graphworld,dev]'
export ROBOCASA365_DATA_ROOT=/path/to/robocasa365
fid-project validate
python scripts/smoke_forward.py
pytest -q
```

## 전처리

CALVIN:

```bash
export CALVIN_DATA_ROOT=/path/to/calvin
python -m preprocess.calvin.inspect_calvin_windows --root "$CALVIN_DATA_ROOT"
python -m preprocess.calvin.compute_action_stats --root "$CALVIN_DATA_ROOT"
python -m preprocess.calvin.precompute_calvin_latents \
  --root "$CALVIN_DATA_ROOT" --output outputs/calvin_latents.pt
```

RoboCasa365:

```bash
export ROBOCASA365_DATA_ROOT=/path/to/robocasa365
python -m preprocess.robocasa365.extract_dataset --scan
python -m preprocess.robocasa365.extract_dataset <task> 0 100
python -m preprocess.robocasa365.make_step_labels <task>
python -m preprocess.robocasa365.embed_steps
python -m preprocess.robocasa365.extract_features 0 1
python -m preprocess.robocasa365.extract_actions <task>
```

RoboCasa365의 필수 순서는 `scene graph label → task/step label → embedding`이다.
시각 feature와 action cache는 그 후 독립적으로 생성할 수 있다. 세부 입·출력은
[preprocess README](preprocess/README.md)에 정리한다.

이미 clone한 저장소라면 `git submodule update --init --recursive`로 시뮬레이터

실제 학습 명령, 출력 위치, 재시작 및 평가 방법은
[실행 안내서](docs/runbook.md)를 따른다.

## 현재 근거와 한계

- 실제 RoboCasa LeRobot batch에서 task adjacency와 현재/미래 scene graph 생성을 확인했다.
- task-scene graph conditioner와 future graph predictor의 forward/backward가 통과했다.
- 16-task dataset 초기화, pretrained checkpoint 로딩, GPU 실제 batch 진행을 확인했다.
- 기존 CALVIN oracle future의 offline MSE 개선은 0.77%로 사전 기준보다 작다.
- 기존 predicted-future CALVIN pilot은 성공 task가 0이므로 성능 근거가 아니다.
- GraphWorld-DP의 공식 폐루프 결과는 아직 생성 중이다.

따라서 현재 단계에서 SOTA 또는 높은 성공률을 주장하지 않는다.
