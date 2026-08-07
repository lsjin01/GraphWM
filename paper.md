# Graph World Model: Technical and Paper Description

## 1. 연구 목표

본 연구의 질문은 **계층적 scene–task graph가 VLA의 행동 생성에 유효한 구조적
조건을 제공하는가**이다. RGB와 instruction만 사용하는 VLA는 물체의 지속성,
부분–전체 관계, 현재 subtask 및 task와 object의 grounding을 암묵적으로 추론해야
한다. 본 프로젝트는 이를 명시적 graph로 표현하고 다음 두 조건을 비교한다.

1. `current graph-token`: 현재 graph \(G_t\)를 VLA에 제공
2. `predicted future graph-token`: 독립 world model이 예측한 미래 graph
   \(\hat G_{t+1}\)를 VLA에 제공

최종 구조는 world model과 VLA를 분리한다.

```text
(O_t, I, G_t) -> World Model -> G_hat_next
(O_t, I, G_hat_next) -> Graph-conditioned VLA -> A_t
```

World model은 candidate action을 입력으로 요구하지 않는다. 따라서 여러 action을
각각 rollout하는 action-conditioned dynamics가 아니라 observation, instruction과
현재 graph로 task-directed future semantic state를 예측한다.

## 2. 문제 정의

관찰 \(O_t\), instruction \(I\), 현재 계층적 scene–task graph \(G_t^{ST}\)가
주어졌을 때 world model은 다음 의미 상태를 예측한다.

\[
\hat G_{t+1}^{ST}=W_\theta(O_t,I,G_t^{ST})
\]

Graph-conditioned policy는 다음처럼 action chunk를 생성한다.

\[
\hat A_t=\pi_\phi(O_t,I,Z(G)),\quad
G\in\{G_t^{ST},\hat G_{t+1}^{ST}\}
\]

\(Z\)는 가변 크기 graph를 고정 개수 graph token으로 변환하는 encoder다.
여기서 \(t+1\)은 반드시 바로 다음 video frame만 의미하지 않는다. 현재
RoboCasa 전체 pretraining cache에서는 연속된 human subtask boundary 사이의
다음 의미 waypoint를 주로 사용한다. Strict next-frame prediction과 semantic
waypoint prediction은 향후 별도 실험으로 구분해야 한다.

## 3. 계층적 scene–task graph

### 3.1 Scene graph

Scene graph는 관찰 object를 중심으로 workspace, fixture, movable object, robot과
functional part의 계층을 표현한다. 단순히 검출 box를 node로 나열하지 않고,
시간에 걸쳐 유지되는 **entity node**와 그 entity를 뒷받침하는 frame/view별
**observation evidence**를 구분한다. 따라서 동일한 cup이 여러 카메라에 나타나거나
잠시 가려져도 가능한 한 하나의 persistent entity로 유지된다.

```text
workspace
├── fixture
│   ├── coffee machine
│   │   ├── button
│   │   └── dispenser
│   └── cabinet
├── movable object
│   └── cup
└── robot
    └── gripper
```

노드는 semantic feature, type, visibility, confidence와 temporal identity를
보존한다. Edge는 `has_part`, `inside`, `on`, `near`, `held_by`,
`under_dispenser`, `observed_by` 등의 구조·공간·상호작용 관계를 나타낸다.
미관측은 관계 제거와 동일하지 않다. Occlusion 동안 persistent node와 마지막으로
검증된 관계를 유지하고, 재관찰 시 appearance, geometry와 temporal consistency로
기존 identity에 연결한다.

Scene graph의 edge는 세 종류로 나뉜다.

- **계층 edge**: `has_part`, `belongs_to`처럼 fixture와 functional part의
  부분–전체 구조를 표현한다.
- **상태/공간 edge**: `inside`, `on`, `near`, `under_dispenser`처럼 조작에
  필요한 현재 배치를 표현한다.
- **관찰/상호작용 edge**: `observed_by`, `held_by`처럼 관측 근거와 robot
  interaction을 표현한다.

관계는 매 frame 독립적으로 다시 만드는 대신 temporal memory에서 갱신한다.
새 evidence가 충분할 때만 관계를 추가하거나 제거하며, 단일 frame의 누락으로
`inside` 또는 `on` 관계를 즉시 삭제하지 않는다. 각 시점에는 전체 graph와 함께
added/removed relation delta를 기록할 수 있으므로 cup이 cabinet에서 나와 coffee
machine 쪽으로 이동하는 변화를 명시적으로 표현할 수 있다.

### 3.2 Task graph

Task graph는 단일 progress scalar가 아니라 다음 계층을 사용한다.

```text
instruction
└── activity
    └── composite
        └── atomic
            └── phase
                └── primitive / recovery
```

동일 depth의 node는 동일 level이며 `decomposes_to`, `precedes`, `on_failure`
edge를 사용한다. 불필요한 verify node와 지나치게 분리된 reach/press는 실행 가능한
effect 단위로 병합한다. 각 leaf는 skill, grounding, precondition과 effect를 가진다.
상위 node는 목표의 의미적 범위를, leaf node는 simulator predicate 또는 관찰
상태로 진행 여부를 판단할 수 있는 실행 단위를 나타낸다. 현재 active leaf와 그
ancestor를 함께 표시하여, action에 따라 어느 branch가 실행 중인지 추적한다.

### 3.3 Task–scene grounding

Task leaf는 관련 persistent scene entity에 연결된다.

```text
pick mug             -> cup, cabinet
place under dispenser -> cup, coffee machine, dispenser
press start button   -> coffee machine, button
```

이 연결은 단순 task progress 표시가 아니라 어떤 object가 현재 subtask의
행동 조건인지 명시한다. 현재 task leaf가 전환되면 leaf의 grounding과 predicate를
기반으로 detector query를 다시 구성할 수 있다.

시점 \(t\)의 결합 graph는 다음과 같이 정의한다.

\[
G_t^{ST}=(V_t^S,V_t^T,E_t^S,E_t^T,E_t^{ST}),
\]

여기서 \(V^S,V^T\)는 scene/task node, \(E^S,E^T\)는 각 graph 내부 edge,
\(E^{ST}\)는 task leaf와 scene entity를 연결하는 grounding edge다. 구현에서는
가변 크기 graph를 padding하여
`scene_nodes`, `scene_adj`, `scene_mask`, `task_nodes`, `task_adj`,
`task_mask`, `grounding` 텐서로 변환한다. `grounding`의 \((i,j)\) 항은 scene
node \(i\)가 task node \(j\)의 실행과 관련되는지를 나타낸다.

## 4. Observation-first open-vocabulary graph

실환경에서는 fixture class, MuJoCo ID 또는 simulator predicate를 사용할 수 없다.
배포 경로는 다음과 같이 모듈화되어 있다.

> **구현·검증 범위 구분.** 이 절은 실환경 배포를 목표로 한 perception 경로의
> 설계와 구성 모듈을 설명한다. 7장의 PrepareCoffee/KettleBoiling closed-loop
> feasibility와 발표용 rollout 영상은 이 경로를 실행한 결과가 아니다. 해당
> 실험에서는 카메라로 Grounding DINO–CLIP–SAM2 graph를 매 frame 재생성하지 않고,
> simulator predicate로 현재 phase와 관계를 판정하여 미리 정의한 task별 graph
> schema를 갱신한다. 따라서 본 문서에서 `perceived graph` 결과와
> `simulator-GT graph` 결과는 별개의 실험 조건이다.

```text
instruction + multi-view RGB video
  -> instruction/domain query vocabulary
  -> Grounding DINO entity and part proposals
  -> CLIP semantic verification
  -> SAM2 persistent tracking
  -> multi-view/temporal relation consensus
  -> bootstrap hierarchical scene graph
  -> constrained Qwen3-VL task decomposition
  -> deterministic task-graph validation
  -> task-to-scene grounding
  -> temporal scene–task graph G_t
```

역할별 기본 구성은 다음과 같다.

| 역할 | 모델/모듈 | 출력 |
|---|---|---|
| Open-vocabulary detection | Grounding DINO base/tiny | label, box, score |
| Semantic verification | CLIP ViT-B/32 | verified/uncertain/rejected |
| Temporal identity | SAM2.1 Hiera Tiny | persistent mask, visibility |
| Task decomposition | Qwen3-VL-8B-Instruct | constrained task JSON |
| Symbolic validation | deterministic validator | executable task graph |
| Relation memory | consensus tracker | persistent relations/deltas |

Open vocabulary는 query 없이 모든 category를 자동 발견한다는 의미가 아니다.
Instruction concept와 kitchen affordance vocabulary를 조합하고, descriptive
synonym을 detector query로 확장한다. Parent entity를 먼저 검출한 뒤 crop 안에서
button, dispenser와 같은 작은 part를 재검출한다.

Detector proposal은 CLIP으로 재검증한다. `uncertain` node는 scene memory에는
유지하지만 추가 evidence 전에는 task grounding을 허용하지 않는다. 동일 label의
다중 카메라 관측도 calibration, depth 또는 tracking evidence 없이 즉시 하나의
entity로 합치지 않고 `same_entity_candidate`로 유지한다.

LLM은 raw graph를 자유롭게 생성하지 않는다. Instruction, 관찰 label, 허용 skill,
predicate와 JSON schema를 입력받아 task hierarchy를 생성한다. 이후 deterministic
validator가 root 수, parent, depth, cycle, edge type, skill, predicate 및 실제
scene grounding을 검사한다. 검증 실패 시 오류를 포함해 제한적으로 repair한다.

전체 생성 절차는 다음 일곱 단계로 정리된다.

1. Instruction을 초기 task concept와 affordance query로 변환한다.
2. Multi-view RGB에서 entity proposal을 만들고, parent crop 내부에서 part를
   재검출한다.
3. CLIP 검증과 SAM2 tracking으로 proposal의 의미와 시간 identity를 확정한다.
4. Multi-view/temporal evidence로 동일 entity 후보를 병합하고 visibility와
   relation memory를 갱신한다.
5. LLM 출력과 deterministic validator로 계층적 task graph를 구성한다.
6. Leaf의 object argument, precondition과 effect를 persistent scene entity에
   grounding한다.
7. Active leaf가 바뀌면 관련 query를 다시 만들고 재탐지한 뒤 \(G_t^{ST}\)를
   tensorize한다.

Feasibility 학습에서는 같은 schema를 유지하되 entity identity, relation과 task
progress를 simulator GT에서 얻는다. 반대로 real-world 배포에서는 MuJoCo object
ID나 fixture annotation 없이 위 observation-first 경로로 같은 graph contract를
채운다. 즉 simulator GT graph와 open-vocabulary graph는 생성 근거가 다르지만,
VLA와 world model이 받는 자료구조는 동일하다.

## 5. Graph world model

### 5.1 독립 observation-conditioned model

독립 world model의 입력 계약은 다음과 같다.

```text
three-view RGB observation tokens
+ proprio token
+ current scene GraphBatch
+ current task GraphBatch
+ task-scene grounding
+ instruction tokens
-> next scene/task nodes and relations
-> affected-node logits
-> next task-scene grounding
```

Scene/task graph는 typed message passing으로 인코딩하고, observation과 instruction
token을 Transformer에서 결합한다. 출력 head는 node feature/delta, adjacency,
affected node 및 grounding을 예측한다. 전체 RoboCasa 사전학습 설정의 모델 크기는
31,555,603 parameters이며 hidden size 512, Transformer 8 layers, graph message
passing 4회를 사용했다.

전체 32-task cache의 target은 RoboCasa human subtask annotation과 episode
metadata로 생성한 **semantic pseudo-GT**다. 이는 simulator를 frame별 replay해
얻은 물리 relation GT와 동일하지 않다. Portable pretraining에는 pseudo-GT를,
정밀 downstream feasibility에는 simulator replay GT를 사용한다.

### 5.2 Action-conditioned sparse transition

저장소에는 이전 연구 경로도 존재한다.

\[
G_t^{ctx}=S(G_t^{ST},a_t),\quad
\Delta\hat G_t=W(G_t^{ctx},a_t),\quad
\hat G_{t+1}^{ST}=\operatorname{Apply}(G_t^{ST},\Delta\hat G_t)
\]

이 경로는 action 영향을 받을 context subgraph를 선택하고 delta를 full graph에
scatter한다. Selector logits는 실제 node/edge 변화로 supervise한다. 다만 현재
논문의 주된 VLA 비교 경로는 candidate action이 필요 없는 독립 world model이다.
두 경로의 목적과 결과를 혼합해 보고하지 않는다.

## 6. Graph-token VLA

Graph-token encoder는 scene/task adjacency에 따라 message passing을 수행하고,
task–scene grounding을 scene representation에 주입한다. Learned query attention
pooling으로 가변 node 집합을 고정 개수 token으로 압축하고 vision condition
sequence 뒤에 연결한다.

### 6.1 Tensor-to-token 변환

입력 graph tensor를 \(X_S,X_T,A_S,A_T,M\)이라 하자. \(X_S,X_T\)는 각각
scene/task node feature, \(A_S,A_T\)는 adjacency, \(M\)은 scene–task
grounding matrix다. 현재 encoder는 다음 순서로 동작한다.

\[
\begin{aligned}
H_S^0 &= W_S X_S,\qquad H_T^0=W_T X_T,\\
\bar H_i &= \frac{\sum_j A_{ij}H_j}{\max(1,\sum_j A_{ij})},\\
H_S^1 &= \operatorname{LN}\left(H_S^0+
  \operatorname{MLP}_S[H_S^0;\bar H_S]\right),\\
H_T^1 &= \operatorname{LN}\left(H_T^0+
  \operatorname{MLP}_T[H_T^0;\bar H_T]\right).
\end{aligned}
\]

그다음 각 scene node에 그 node와 연결된 task representation을 주입한다.

\[
\tilde H_S=H_S^1+
\frac{M H_T^1}{\max(1,\sum_j M_{ij})}.
\]

즉 cup node는 단순 appearance뿐 아니라 현재 `pick mug` 또는
`place under dispenser` leaf와 연결되었다는 task context도 갖게 된다.
Padding node는 mask로 attention에서 제외한다.

마지막으로 \(K\)개의 learned query \(Q\)가 모든 유효 scene/task node에
8-head cross-attention을 수행한다.

\[
Z_G=\operatorname{Proj}\left(
\operatorname{MHA}(Q,[\tilde H_S;H_T^1],[\tilde H_S;H_T^1])
\right),\qquad Z_G\in\mathbb{R}^{K\times d_{\mathrm{obs}}}.
\]

이 query pooling은 node 수가 episode와 frame마다 달라도 Diffusion VLA에 항상
동일한 수의 token을 제공한다. 4-token 실험은 강한 압축과 낮은 연산량을,
25-token 실험은 더 많은 object/part/task 정보를 보존하는 조건을 검증한다.
Token 수가 다른 결과는 같은 capacity의 직접 대조로 해석하지 않고, 동일 token
수 안에서 baseline/current/future를 비교한다.

현재 구현의 message passing은 rich graph를 tensorize할 때 node type과 semantic
state를 node feature에 보존하지만, edge relation type 자체는 adjacency로
축약한다. 따라서 `inside`와 `near`의 차이는 node state에 반영될 수 있으나
relation-specific weight를 사용하는 typed GNN은 아니다. 이는 실험 결과를
과장하지 않기 위해 명시해야 할 현재 병목이며, 향후 relation embedding 또는
typed graph attention으로 확장할 수 있다.

### 6.2 VLA condition sequence

```text
Current:
  RGB/proprio observation tokens
  + Z(G_t)
  -> Diffusion Transformer -> action sequence

Predicted future:
  (O_t, I, G_t) -> frozen WM -> G_hat_next
                    -> Z(G_hat_next)
  RGB/proprio observation tokens
  + Z(G_hat_next)
  -> Diffusion Transformer -> action sequence
```

Graph token은 별도 action head의 출력이 아니라 기존 observation condition
sequence 뒤에 추가된다. 따라서 diffusion action denoising backbone은 image,
proprioception과 graph context를 함께 참조한다. Graph-token 수만큼 condition
길이는 증가하지만 action horizon과 action representation은 바뀌지 않는다.

Current feasibility에서는 학습과 평가 모두 simulator GT current graph를 사용한다.
Future closed-loop에서는 정답 future graph를 직접 제공하지 않고, 현재 observation,
instruction과 current graph를 frozen WM에 입력해 예측한 graph를 사용한다.
Offline oracle \(G_{t+1}\) 실험은 future information의 upper bound이며 최종
predicted-future rollout과 구분한다.

Predicted-future 경로에서는 WM의 global token을 제외한 predicted scene/task node
token을 고정 개수 learned query로 다시 pooling한 뒤 VLA observation dimension으로
projection한다. WM은 VLA 학습 중 frozen 상태이므로 current와 future 비교에서
VLA optimizer가 WM까지 공동으로 바꾸는 혼입을 막는다. Current와 future 실험은
같은 \(K\), 같은 VLA initialization, 학습 budget과 evaluation seed를 사용하고
graph source만 \(G_t\)와 \(\hat G_{t+1}\)로 다르게 둔다.

### 6.3 Fine-tuning 범위와 동결 설정

본 feasibility 실험은 LoRA 또는 다른 parameter-efficient fine-tuning을 사용하지
않는다. RoboCasa Human-300 pretrained Diffusion Policy checkpoint에서 model
weight만 불러온 뒤, 아래 VLA 구성 요소를 end-to-end로 **full fine-tuning**한다.

| 구성 요소 | Baseline | Current graph-token | Predicted-future graph-token |
|---|---:|---:|---:|
| RGB observation encoder (ResNet18) | 학습 | 학습 | 학습 |
| Diffusion Transformer/action denoiser | 학습 | 학습 | 학습 |
| Current hierarchical graph encoder | 없음 | 학습 | forward에 사용하지 않음 |
| WM scene/task projection과 token pooling adapter | 없음 | 없음 | 학습 |
| Independent graph world model | 없음 | 없음 | **동결** |
| Grounding DINO, CLIP, SAM2, Qwen3-VL | 학습 밖 | 학습 밖 | 학습 밖 |

구체적으로 optimizer는 Diffusion Transformer, observation encoder 및 실제로
사용되는 graph-token module의 parameter를 AdamW parameter group에 포함한다.
따라서 “graph head만 추가 학습하고 VLA backbone은 고정한 실험”이 아니다.
PrepareCoffee 실행 설정은 `training.freeze_encoder=false`를 명시하며,
KettleBoiling의 Transformer workspace도 observation encoder를 optimizer에
포함하므로 vision backbone까지 gradient가 전달된다. 모든 비교군은 같은 pretrained
initialization에서 출발해 동일한 15 epoch, epoch당 최대 500 train step과 optimizer
schedule을 사용한다.

Current 조건에서는 `HierarchicalGraphTokenEncoder`의 scene/task projection,
message-passing MLP, LayerNorm, learned query, multi-head pooling 및 output
projection을 VLA와 함께 학습한다. Baseline에는 이 module 자체가 없으므로 graph
조건에서 증가한 소규모 parameter 수는 허용하되 반드시 별도로 보고한다.

Predicted-future 조건에서는 사전학습된 약 31.6M-parameter independent WM을
`requires_grad=False`와 evaluation mode로 고정하고, WM forward도
`no_grad`에서 수행한다. 대신 predicted scene/task node를 VLA token 공간으로
옮기는 scene/task projection, summary attention, learned future query,
future-token pooling 및 output projection은 action loss로 학습한다. 즉 이 실험은
WM을 action loss로 재학습하는 joint training이 아니라, **frozen WM + trainable
graph-token adapter + full VLA fine-tuning**이다.

독립 WM 자체의 RoboCasa pretraining은 별도 단계다. 이 단계에서는 LoRA를 사용하지
않고 WM core 전체를 scratch부터 AdamW로 학습한다. 반면 WM 입력인 observation 및
instruction embedding을 만드는 foundation encoder는 WM parameter에 포함하지
않으며, 미리 계산한 token 또는 runtime의 frozen visual encoder를 사용한다.

Grounding DINO, CLIP, SAM2와 Qwen3-VL도 VLA action loss로 fine-tuning하지 않는다.
이들은 graph cache를 만드는 offline perception/task-structuring 단계에서 inference
module로 사용된다. Simulator GT feasibility에서는 이 perception model을 통과하지
않고 동일한 scene–task graph schema의 GT tensor를 공급한다.

## 7. Feasibility 실험

### 7.1 비교 원칙

본 절의 graph는 **online simulator-GT graph**다. Rollout 중 grasp, fixture
contact, receptacle placement, button/knob state와 success predicate를 읽어 현재
상태를 매 decision 갱신하지만, 카메라 RGB에서 object category, persistent identity,
part와 relation을 open-vocabulary 방식으로 추론하지는 않는다. Graph node schema,
task hierarchy와 가능한 relation type은 task별 template로 고정되어 있다.

발표용 3-camera 영상의 하단 graph도 같은 조건을 시각화한다. 즉 RGB 화면과
동시에 갱신되지만 RGB로부터 생성된 graph가 아니라, 해당 시점 simulator predicate가
선택한 GT graph state다. Baseline 영상의 graph는 분석용 overlay일 뿐 baseline
정책 입력에는 사용되지 않는다.

- 동일 pretrained VLA initialization
- 동일 task dataset, training seed와 epoch/update budget
- 동일 trainable backbone 범위와 optimizer 설정
- 각 task 내부에서 current/future의 동일 graph-token capacity
- 동일 evaluation seed를 사용하는 paired closed-loop rollout
- current와 future 사이에는 graph source만 변경

### 7.2 PrepareCoffee

50개 paired seed `900000`–`900049`에서:

| 모델 | 성공 | SR |
|---|---:|---:|
| RGB baseline | 2/50 | 4% |
| graph-token current | 14/50 | 28% |
| predicted future graph-token | 13/50 | 26% |

세 결과는 동일한 pretrained initialization과 training seed 17, batch size
64/GPU, 15 epochs, global step 7515를 사용하고 동일한 paired evaluation seed
`900000`–`900049`에서 평가한 three-way fair comparison이다. Baseline rollout은
초기 15개 seed와 추가 35개 seed의 shard로 저장되었지만, 합집합은 current/future와
동일한 50개 seed를 정확히 포함한다. 따라서 baseline은 참고값이 아니라 정식
대조군으로 사용한다. 관측된 절대 SR 차이는 current가 baseline 대비 +24%p,
predicted future가 baseline 대비 +22%p이다.

### 7.3 KettleBoiling

동일한 50개 seed `910000`–`910049`에서:

| 설정 | RGB baseline | Current | Future |
|---|---:|---:|---:|
| 4 graph tokens | 5/50 (10%) | 8/50 (16%) | 14/50 (28%) |
| 25 graph tokens | 5/50 (10%) | 9/50 (18%) | 8/50 (16%) |

4-token과 25-token 학습은 모두 seed 17, 15 epochs, global batch 192와 동일
optimizer-step budget을 사용했다. Token 수를 늘리는 것 자체가 일관된 향상을
보장하지 않았다. 단일 training seed와 50 rollout 결과이므로 token-count 효과와
학습 변동을 분리하려면 multi-seed ablation이 필요하다.

상세 confidence interval, paired outcome 및 artifact는
[FEASIBILITY_STUDY.md](FEASIBILITY_STUDY.md)에 기록한다.

## 8. 논문에서 가능한 주장

현재 증거는 다음 주장을 지지한다.

1. 계층적 scene–task graph를 고정 graph token으로 VLA에 연결하는 경로가 실제로
   학습되고 closed-loop action을 생성한다.
2. 서로 다른 두 RoboCasa task에서 current와 predicted-future graph 모델 모두
   0이 아닌 task success를 보였다.
3. Graph 변경 시 고정 diffusion noise의 action이 변하므로 graph conditioner가
   완전히 무시되는 구현은 아니다.
4. Offline held-out action prediction에서 aligned graph가 RGB-only와 shuffled
   graph보다 좋은 결과를 보여 action-relevant information을 포함한다.

현재 증거만으로 다음을 주장해서는 안 된다.

- Graph가 RGB-only보다 통계적으로 유의하게 우수하다.
- Predicted future graph가 current graph보다 우수하다.
- Open-vocabulary perceived graph가 GT graph와 같은 rollout 성능을 낸다.
- CALVIN 또는 실제 로봇에 이미 end-to-end 일반화되었다.

가장 정확한 결론은 다음과 같다.

> GT current graph와 WM-predicted future graph를 VLA condition으로 사용하는
> 기술적 feasibility는 두 RoboCasa task에서 확인되었다. PrepareCoffee에서는
> 동일 조건의 three-way baseline/current/future 평가에서 graph-conditioned
> 모델의 더 높은 관측 SR도 확인되었다. 그러나 확정적인 통계적 성능 이득과 future
> prediction의 추가 이득을 입증하려면 더 많은 독립 training seed와 task,
> perceived-graph closed-loop 실험이 필요하다.

## 9. Simulator 의존성과 일반화

`GraphBatch`와 independent WM은 simulator ID를 입력으로 요구하지 않으므로 구조
자체는 simulator 전용이 아니다. 그러나 현재 RoboCasa checkpoint와 모든 adapter가
CALVIN에 곧바로 적용되는 것은 아니다.

| 구성 요소 | CALVIN/real 적용 판단 |
|---|---|
| GraphBatch, graph-token encoder, independent WM | 구조 재사용 가능 |
| Grounding DINO + CLIP + SAM2 | 구조 재사용 가능, domain 검증 필요 |
| Constrained LLM task graph | ontology/schema 교체 필요 |
| RoboCasa pseudo-GT/replay builder | 직접 재사용 불가 |
| RoboCasa VLA wrapper/evaluator | dataset/environment adapter 필요 |
| RoboCasa WM/VLA checkpoint | fine-tuning과 별도 평가 필요 |

CALVIN에서는 `rgb_static`, `rgb_gripper`, 실제 `robot_obs`, language annotation과
`rel_actions`를 canonical sample로 변환해야 한다. `scene_obs`와 success oracle은
teacher label에만 사용하고 rollout 입력에서는 제거해야 한다. Episode/sequence
단위 split과 official long-horizon protocol을 따라 leakage를 방지해야 한다.

추가로 현재 WM은 persistent entity slot을 가정하므로 진정한 open world를 위해
node birth/death, existence logit, uncertainty propagation과 multi-step stochastic
future modeling이 필요하다.

## 10. 다음 연구 단계

1. 두 task에서 baseline/current/future를 동일 script와 100개 이상 paired seed로
   평가하고 McNemar exact test와 paired bootstrap CI를 보고한다.
2. 여러 training seed로 4/25-token capacity ablation을 반복한다.
3. GT current graph를 perceived current graph로 교체해 perception gap을 측정한다.
4. Perceived graph를 독립 WM에 넣어 multi-step error accumulation을 평가한다.
5. Seen/composite/unseen RoboCasa official split으로 확장한다.
6. CALVIN observation/teacher/policy adapter와 leakage test를 구현한다.
7. Node/edge/grounding metric과 VLA closed-loop success를 함께 보고한다.
8. 업그레이드된 perceived graph를 3.353B π0.5에 gated cross-attention으로
   연결해 baseline/current/future paired ablation을 수행하고, 2.724B GR00T
   N1.5에서 강한 baseline에 대한 보조 타당성을 재검증한다. 상세 프로토콜은
   [docs/LARGE_VLA_FEASIBILITY.md](docs/LARGE_VLA_FEASIBILITY.md)에 기록한다.
