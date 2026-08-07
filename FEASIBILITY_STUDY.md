# Graph-conditioned VLA Feasibility Study

## 1. 문서 목적

이 문서는 계층적 scene–task graph가 VLA의 행동 생성에 실제로 유용한지를 확인하기
위해 진행한 과정을 정리한다. 최종 목표인 open-vocabulary perception과 독립적인
graph world model을 한 번에 검증한 것이 아니라, 실패 원인을 분리할 수 있도록
단계적으로 feasibility를 확인했다.

핵심 연구 질문은 다음 세 가지다.

1. 정확한 graph가 제공되면 RGB-only VLA보다 행동 생성에 도움이 되는가?
2. 현재 graph와 world model이 예측한 future graph 중 어느 조건이 더 유효한가?
3. 한 task의 우연한 결과가 아니라 서로 다른 두 manipulation task에서도
   graph-conditioned policy가 정상적으로 학습되고 성공하는가?

본 문서의 최종 closed-loop 대상은 RoboCasa의 `PrepareCoffee`와
`KettleBoiling` 두 task다.

## 2. 실험 범위와 용어

### 2.1 Baseline

Baseline은 RGB observation과 instruction으로 action chunk를 생성하는 Diffusion
VLA다. Graph 입력과 graph-token conditioner를 사용하지 않는다.

### 2.2 Graph-token current

현재 시점 \(t\)의 계층적 scene–task graph \(G_t\)를 graph-token encoder로 압축해
VLA condition sequence에 추가한다.

```text
RGB observation O_t
instruction I
current hierarchical graph G_t
  -> typed graph message passing
  -> learned-query attention pooling
  -> fixed-count graph tokens
  -> Diffusion VLA
  -> action chunk
```

Graph에는 scene hierarchy, task hierarchy, scene relation, task progress와
task–scene grounding이 포함된다. 가변 개수 node를 그대로 Transformer에 넣지 않고
고정 개수 token으로 압축해 기존 vision token 뒤에 연결한다.

Closed-loop feasibility에서 current graph는 simulator state로 만든 GT graph다.
따라서 이 조건은 perception 오차를 제거한 **graph 정보의 상한 실험**이다.

### 2.3 Graph-token future

현재 observation, instruction과 current graph를 frozen graph world model에 넣고,
world model이 예측한 다음 의미 상태 graph를 graph token으로 압축해 VLA에 제공한다.

```text
(O_t, I, G_t)
  -> frozen graph world model
  -> predicted future graph G_hat_next
  -> graph-token encoder
  -> Diffusion VLA
  -> action chunk
```

평가 시 정답 미래 graph를 직접 제공하는 oracle-future 방식이 아니다. 현재 시점에
사용 가능한 입력으로 world model이 future graph를 만들고, VLA는 그 예측 결과를
사용한다. Offline 단계에서 사용했던 oracle \(G_{t+1}\) 실험은 미래 graph 정보의
상한을 확인하기 위한 별도 분석이며 최종 closed-loop future 결과와 구분한다.

## 3. Feasibility 확인 과정

### 3.1 최소 graph와 tensor 경로 검증

처음에는 robot, object, fixture, task로 구성된 작은 proxy graph를 사용해 다음을
검증했다.

- `GraphBatch`의 node/edge/mask shape가 학습과 inference에서 일치하는지
- graph conditioner가 checkpoint에 저장되고 다시 strict load되는지
- graph 입력을 변경했을 때 동일 noise의 action 출력이 실제로 달라지는지
- graph를 껐을 때 RGB-only 경로로 정상적으로 돌아가는지

이 단계는 graph의 의미적 완성도를 검증한 것이 아니라 graph 입력이 VLA에서
무시되거나 연결이 끊기는 구현 오류를 제거하기 위한 단계였다.

PrepareCoffee pipeline verification에서 current와 future conditioner 모두 호출됐고,
고정 diffusion noise에서 graph 변경에 따라 action이 달라지는 것을 확인했다.

| Condition | fixed-noise action L2 delta | graph changes action |
|---|---:|---|
| current graph-token | 0.05560 | yes |
| predicted future graph-token | 0.08092 | yes |

근거 artifact:
`outputs/verification/preparecoffee_graph_pipeline.json`

### 3.2 계층적 scene–task graph 구성

Proxy graph 이후 scene graph를 관찰 object 중심의 계층 구조로 확장했다.

```text
kitchen/workspace
├── fixture
│   └── functional part
├── movable object
└── robot
```

Task graph도 단일 progress node가 아니라 다음 계층을 갖도록 구성했다.

```text
instruction
└── activity
    └── composite subtask
        └── atomic/interaction step
```

Task leaf는 관련 scene entity에 grounding edge로 연결된다. 동일 level node는 같은
depth에 있고, 현재 진행 중인 subtask는 simulator predicate와 task progress로
갱신된다. 미관측 object는 즉시 삭제하지 않고 persistent memory에 유지하도록
scene graph의 시간 병합도 추가했다.

### 3.3 GT graph cache 생성

RoboCasa episode의 simulator state, metadata와 task annotation을 정렬해 frame 또는
의미 상태별 graph cache를 생성했다. GT cache는 다음 정보를 보존한다.

- scene node feature와 validity mask
- scene adjacency/relation
- task node와 task hierarchy
- current task stage/progress
- task–scene grounding
- 다음 의미 상태 또는 future target
- source frame, episode와 action alignment

이 cache는 graph feasibility를 perception 성능과 분리하기 위한 teacher 데이터다.
실환경 배포에서는 같은 GT를 얻을 수 없으며 open-vocabulary detector/tracker가
current graph를 대신 생성해야 한다.

### 3.4 Offline action 예측으로 graph 정보량 확인

Closed-loop rollout 전에 held-out episode에서 graph가 action target에 정보를
제공하는지 확인했다. PrepareCoffee의 layout-disjoint test 112 episode,
5 training seed 실험에서 aligned current GT graph는 RGB-only 대비 normalized
action MAE를 평균 6.105% 개선했다. Shuffled graph는 평균 0.374% 악화됐다.

이는 단순 parameter 증가만으로 생긴 개선이라면 shuffled graph에서도 같은 이득이
나와야 한다는 반례를 제공한다. 다만 MAE는 rollout success가 아니므로 이 단계만으로
robot task 성능 향상을 결론내리지 않았다.

Oracle \(G_{t+1}\) graph-token도 held-out action prediction에서 RGB 대비 episode-paired
MAE를 평균 10.778% 개선했고 shuffled future graph는 개선하지 못했다. 이 결과는
미래 graph가 action에 유용할 가능성을 보여주는 upper bound일 뿐, 평가 시 미래
정답을 사용할 수 있다는 뜻은 아니다.

근거 artifact:

- `outputs/experiments/preparecoffee/large_5seed_summary.json`
- `outputs/experiments/preparecoffee/oracle_future_t1_tokens_v5_5seed_summary.json`

### 3.5 공정 비교 조건 정리

초기 실험에서는 checkpoint, seed, epoch, batch 또는 graph gate 상태가 서로 달라
직접 비교하기 어려운 실행도 있었다. 최종 feasibility에서는 다음 원칙을 적용했다.

- 동일한 pretrained VLA initialization
- 동일 training seed 17
- 동일 task dataset과 held-out object/layout 조건
- condition별 15 epoch 추가 학습
- 동일 optimizer-step budget과 trainable backbone 범위
- 같은 global batch를 사용하도록 GPU 수에 따라 per-GPU batch 조정
- 각 task 내부에서 동일한 graph-token interface와 capacity로 current/future 비교
- 동일한 50 evaluation seed로 paired closed-loop rollout
- current와 future의 차이는 graph source만 유지

KettleBoiling 최종 pair는 4 GPU × per-GPU batch 48로 global batch 192를 사용하고,
current와 future 모두 25 graph tokens를 사용했다. PrepareCoffee current/future도
복구·검증된 동일 graph pipeline과 동일 seed 범위를 사용해 다시 평가했다.
다만 PrepareCoffee의 보존된 평가 요약에는 legacy 학습 당시의 정확한 query-token
수가 직렬화되어 있지 않으므로, 이 문서에서는 PrepareCoffee를 수치상 25-token
모델이라고 단정하지 않는다.

## 4. Closed-loop 평가

### 4.1 PrepareCoffee

평가 protocol:

- 50 paired rollouts
- seeds `900000`–`900049`
- current와 future에 정확히 같은 seed 집합 사용
- success는 simulator task reward가 0보다 큰지로 판정

| Model | Success | SR | Wilson 95% CI |
|---|---:|---:|---:|
| graph-token current | 14 / 50 | 28% | 17.5–41.7% |
| graph-token future | 13 / 50 | 26% | 15.9–39.6% |

Paired outcome:

| Outcome | Count |
|---|---:|
| both success | 4 |
| current only | 10 |
| future only | 9 |
| both fail | 27 |

근거 artifact:
`outputs/experiments/preparecoffee/current_vs_future_seed17_50_rerun/summary.json`

이 task에서 current가 future보다 1회 더 성공했지만 절대 차이는 2%p에 불과하다.
현재 표본으로 future가 current보다 우수하거나 열등하다고 결론낼 수 없다.

### 4.2 KettleBoiling

KettleBoiling에서는 먼저 4-token current/future pair를 평가한 뒤 graph-token
capacity를 25개로 확장해 재학습·재평가했다. 두 실행 모두 seed 17, 15 epochs,
500 train steps/epoch와 global batch 192를 사용했다. 4-token 학습은
3 GPU × per-GPU batch 64, 25-token 학습은 4 GPU × per-GPU batch 48이었다.

#### 4-token 결과

평가 protocol은 seeds `910000`–`910049`의 50 paired rollouts이며 baseline,
current와 future가 같은 seed 집합을 사용했다.

| Model | Success | SR | Wilson 95% CI |
|---|---:|---:|---:|
| RGB-only baseline | 5 / 50 | 10% | 4.3–21.4% |
| graph-token current, 4 tokens | 8 / 50 | 16% | 8.3–28.5% |
| graph-token future, 4 tokens | 14 / 50 | 28% | 17.5–41.7% |

4-token current/future의 paired outcome은 both success 3, current only 5,
future only 11, both fail 31이었다. Future가 current보다 수치상 12%p 높았지만
표본 수가 50이고 confidence interval이 겹치므로 확정적인 우월성으로 해석하지
않는다.

근거 artifact:
`outputs/experiments/kettleboiling/fair_50_seed17_runtime/summary.json`

#### 25-token 결과

평가 protocol:

- 50 paired rollouts
- seeds `910000`–`910049`
- held-out object instances
- layouts/styles 9와 10
- current와 future 모두 25 graph tokens
- seed 17, 15 epochs, global batch 192

| Model | Success | SR | Wilson 95% CI |
|---|---:|---:|---:|
| graph-token current, 25 tokens | 9 / 50 | 18% | 9.8–30.8% |
| graph-token future, 25 tokens | 8 / 50 | 16% | 8.3–28.5% |

Paired outcome:

| Outcome | Count |
|---|---:|
| both success | 3 |
| current only | 6 |
| future only | 5 |
| both fail | 36 |

근거 artifact:
`outputs/experiments/kettleboiling/fair_50_seed17_tokens25/summary.json`

같은 50 seeds로 평가한 RGB-only baseline artifact에서는 5/50, SR 10%가
기록됐다. 이 baseline 결과는
`outputs/experiments/kettleboiling/fair_50_seed17_runtime/summary.json`에 있다.
Current와 future 모두 baseline보다 수치상 높지만, 성공 횟수가 작고 confidence
interval이 겹치므로 통계적으로 확정된 우월성으로 표현하지 않는다.

4-token과 25-token 결과를 직접 비교하면 current는 16%에서 18%로 2%p
증가했지만 future는 28%에서 16%로 12%p 감소했다. 따라서 token 수를 늘리는 것
자체가 일관된 성능 향상을 보장하지 않았다. Graph capacity 효과와 학습 변동을
분리하려면 여러 training seed를 사용한 token-count ablation이 추가로 필요하다.

## 5. 두 task 결과 종합

| Task / token setting | RGB baseline | Graph-token current | Graph-token future | Current–future |
|---|---:|---:|---:|---:|
| PrepareCoffee | 별도 fair run 2/50 (4%) | 14/50 (28%) | 13/50 (26%) | +2%p current |
| KettleBoiling, 4 tokens | 5/50 (10%) | 8/50 (16%) | 14/50 (28%) | +12%p future |
| KettleBoiling, 25 tokens | 5/50 (10%) | 9/50 (18%) | 8/50 (16%) | +2%p current |

PrepareCoffee baseline 2/50은
`fair_ablation_seed17_additional35/combined_50_summary.json`에서 가져온 이전 fair
baseline이다. Current/future의 최종 50-seed 재평가와 동일 seed 범위를 쓰지만,
세 모델을 한 실행 script에서 동시에 평가한 단일 three-way artifact는 아니다.
따라서 발표에서는 baseline 대비 차이를 참고값으로 표시하고, current 대 future의
paired 결과와 구분해야 한다.

KettleBoiling baseline은 graph-token 수와 무관한 RGB-only 모델이며 같은 50 seed
평가를 사용한다. 4-token과 25-token 결과를 모두 보고하되, graph capacity를
확장한 주 비교 결과는 25-token pair로 구분한다.

## 6. 결론

### 6.1 확인된 사실

1. Graph-token current와 predicted future 경로 모두 checkpoint load부터
   closed-loop action 생성까지 실제로 동작한다.
2. 두 모델 모두 graph를 변경하면 diffusion action이 변하므로 graph conditioner가
   무시되는 구현은 아니다.
3. PrepareCoffee와 KettleBoiling 두 task 모두 current와 future graph-token 모델에서
   0이 아닌 closed-loop success가 나왔다.
4. 두 task에서 current와 future 성능은 매우 유사했다.
   PrepareCoffee는 28% 대 26%, KettleBoiling은 18% 대 16%였다.
5. 두 task 모두 current가 1/50회 앞섰지만, 2%p 차이로 우열을 주장할 수 없다.
6. Offline held-out action prediction에서는 aligned graph가 RGB와 shuffled graph보다
   일관되게 좋은 결과를 보여 graph가 action-relevant information을 포함함을
   뒷받침한다.
7. KettleBoiling 4-token 실행에서는 current 16%, future 28%가 나왔지만 25-token
   실행에서는 각각 18%, 16%였다. Token 수 증가에 따른 일관된 향상은 관찰되지
   않았다.

### 6.2 Feasibility 판단

결과는 **계층적 scene–task graph를 token으로 압축해 VLA에 제공하는 연구 방향이
실행 가능하다**는 feasibility를 지지한다. Graph-conditioned policy가 서로 다른
두 task에서 학습과 closed-loop 성공을 모두 보였고, future graph 경로도 current와
비슷한 성공률을 유지했다.

그러나 현재 결과만으로 다음을 주장할 수는 없다.

- graph-token이 RGB-only보다 통계적으로 유의하게 우수하다.
- predicted future graph가 current graph보다 우수하다.
- open-vocabulary perceived graph에서도 GT graph와 같은 성능을 얻는다.
- RoboCasa 밖의 CALVIN 또는 실제 로봇으로 이미 일반화된다.

따라서 가장 정확한 결론은 다음과 같다.

> GT 또는 WM graph를 VLA condition으로 사용하는 방식은 두 RoboCasa task에서
> non-zero closed-loop success를 보였고 기술적 feasibility가 확인됐다.
> 다만 current와 future의 차이는 아직 유의하지 않으며, graph의 확정적인 성능
> 향상과 배포 가능성을 입증하려면 동일 three-way 재평가, 더 많은 seed/task,
> perceived-graph rollout이 필요하다.

## 7. 다음 검증 단계

1. 두 task에서 baseline/current/future를 하나의 평가 script와 동일 100개 이상
   seed로 다시 paired 평가한다.
2. McNemar exact test와 paired bootstrap confidence interval을 사전 정의해 보고한다.
3. Current GT graph를 open-vocabulary perceived current graph로 교체해
   perception gap을 측정한다.
4. WM 입력도 GT current graph에서 perceived current graph로 교체해 error
   accumulation을 평가한다.
5. PrepareCoffee/KettleBoiling 외 seen task와 held-out task로 확장한다.
6. CALVIN adapter 이후 공식 long-horizon protocol에서
   RGB/current/predicted-future를 같은 조건으로 비교한다.

## 8. 주요 재현 artifact

```text
outputs/verification/preparecoffee_graph_pipeline.json
outputs/experiments/preparecoffee/large_5seed_summary.json
outputs/experiments/preparecoffee/oracle_future_t1_tokens_v5_5seed_summary.json
outputs/experiments/preparecoffee/current_vs_future_seed17_50_rerun/summary.json
outputs/experiments/preparecoffee/fair_ablation_seed17_additional35/combined_50_summary.json
outputs/experiments/kettleboiling/fair_50_seed17_runtime/summary.json
outputs/experiments/kettleboiling/fair_50_seed17_tokens25/summary.json
```
