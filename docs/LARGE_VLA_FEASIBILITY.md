# 3B+ VLA graph feasibility plan

## 목적

업그레이드된 perceived scene–task graph가 소형 Diffusion Policy에만 유효한
부가정보인지, 3B 이상 foundation VLA에서도 action 성능을 높이는지 검증한다.
모델 간 leaderboard 순위를 다시 만드는 실험이 아니라, **동일한 대형 VLA에서
graph branch 하나만 바꾸는 paired ablation**이 핵심이다.

## RoboCasa365 leaderboard 후보

2026-08-05 공개 leaderboard 기준으로 3B 이상이며 공개 RoboCasa 코드와
checkpoint를 확인할 수 있는 우선 후보는 다음과 같다.

| 우선순위 | 모델 | 규모 | RoboCasa365 overall SR | 선택 판단 |
|---|---:|---:|---:|---|
| 1 | π0.5 | 3.353B (실측) | 16.9% | 엄격한 3B+ 주 실험. 공개 openpi 및 RoboCasa Human300 checkpoint |
| 2 | GR00T N1.5 | 2.724B (실측) | 23.9% | “3B급” 보조 실험. 공개 RoboCasa adapter/checkpoint, non-zero baseline |
| 보류 | GR00T N1.6 | 약 3B | 21.9% | N1.5와 계열이 중복되어 초기 feasibility에는 불필요 |
| 제외 | 비공개 checkpoint/학습 경로 모델 | 3B+ 가능 | 다양 | graph-only 차이를 재현하고 검증하기 어려움 |

공식 leaderboard의 split은 Atomic-Seen 18개, Composite-Seen 16개,
Composite-Unseen 16개이며, Human300으로 학습한 정책을 같은 50개 target
task에서 평가한다.

GR00T N1.5는 일반적으로 3B급으로 분류되지만 다운로드한 RoboCasa checkpoint의
safetensors를 직접 합산하면 2,724,163,520 parameters다. 따라서 “3B 이상”을
엄격하게 적용하는 주 실험에는 3,353,433,872 parameters로 확인된 π0.5를 사용한다.

## 1차 구현: π0.5 + graph tokens

Graph encoder 출력은 다음 contract를 사용한다.

```text
hierarchical scene–task graph
  -> graph encoder / frozen WM
  -> graph tokens [B, Ng, 512], graph mask [B, Ng]
  -> trainable projection 512 -> d_model(π0.5)
  -> gated cross-attention in the action expert
  -> residual action hidden states
```

초기 gate는 완전히 닫지 않고 작은 양수로 초기화한다. RGB/language/state
backbone의 입력 형식과 action representation은 변경하지 않는다. Graph token을
이미지 patch로 위장하거나 instruction 문자열로 직렬화하지 않는다. 이 방식은
node identity, task hierarchy와 padding mask를 유지하며 graph branch의 영향을
별도로 측정할 수 있다.

## 공정 비교 조건

동일한 공식 π0.5 RoboCasa Human300 75k checkpoint에서 아래 세 모델을 각각
시작한다.

1. `large_baseline`: 원본 VLA, graph module 없음
2. `large_current_graph`: 업그레이드된 online current graph token 사용
3. `large_future_graph`: 동일 current graph를 frozen WM에 넣어 예측한 future
   graph token 사용

세 조건에서 다음 항목을 완전히 고정한다.

- training demonstrations와 sampling order
- optimizer step 수, global batch, LR schedule, augmentation
- backbone freeze/LoRA/full-finetuning 범위
- training seed와 diffusion/flow noise
- action horizon과 observation history
- rollout task, initial state 및 paired evaluation seed

Graph 조건만 추가 파라미터가 생기는 것은 허용하되 전체/학습 가능 파라미터 수를
각각 보고한다. Baseline에 가짜 graph module을 붙여 파라미터 수만 맞추지는 않는다.
대신 graph module의 파라미터와 계산량을 명시한다.

## 단계별 실행 기준

### Stage A — 입력 검증

- 한 batch에서 graph node/edge/mask와 active subtask를 사람이 확인한다.
- graph shuffle, zero graph, correct graph에서 action output이 구분되는지 검사한다.
- padded node에 대한 attention이 0인지 검사한다.
- simulator future leakage가 rollout policy 입력에 섞이지 않는지 검사한다.

### Stage B — 저비용 feasibility

- Atomic-Seen 2개와 Composite-Seen 2개 task
- 동일 training seed 1개
- task당 최소 50 paired rollouts
- baseline/current/future를 동일 update 수로 학습

진행 조건은 baseline SR이 0이 아니고, correct graph가 shuffled/zero graph보다
offline action metric 또는 closed-loop paired success에서 나쁜 방향으로 붕괴하지
않는 것이다.

### Stage C — 확장 검증

- training seed 최소 3개
- 공식 50-task split
- SR, split별 SR, paired bootstrap 95% CI, McNemar exact test
- graph quality별 성능, node/edge/grounding metric과 SR의 상관관계
- latency, peak VRAM, 전체/학습 가능 parameter 수

## 다운로드 및 restore 검증

- openpi commit: `ca4c6d710db75e276bc7c866a57bd7e4aee5b6e8`
- checkpoint:
  `checkpoints/robocasa365_pi05/pi05_pretrain_human300/multitask_learning/75000`
- 모델 params와 normalization asset만 저장하고 이전 optimizer/train state는
  공정 비교에 재사용하지 않는다.
- 공식 `openpi.models.model.restore_params()` GPU smoke test 통과
- 복원 leaf: 51개
- 복원 parameter: 3,353,433,872
- finite sample 검사: 통과

GR00T 보조 checkpoint와 정확한 leaderboard commit도 각각
`checkpoints/robocasa365_gr00t_n1_5`와 `third_party/Isaac-GR00T`에 보존한다.

## 해석 제한

Oracle simulator graph 결과는 graph 정보의 upper bound일 뿐 deployable
leaderboard 결과로 보고하지 않는다. 주 결과는 observation으로 생성한 current
graph와 그 graph를 입력받은 WM future prediction이어야 한다. 대형 모델에서
current/future가 baseline보다 좋아질 때에만 “graph가 3B급 VLA에도 유효하다”는
주장을 할 수 있다.
