# Graph Representation and Model Interface

이 문서는 `graph_world_model` 프로젝트에서 계층적 scene–task graph가 어떻게
저장되고, Current/Future graph-token VLA와 world model(WM)에 어떻게 전달되는지
설명한다. 아래 내용은 목표로 하는 확장 구조가 아니라 **현재 구현된 코드 경로**를
기준으로 한다.

## 1. 전체 구조

한 시점 \(t\)의 graph는 다음 세 부분으로 구성된다.

\[
G_t=(G_t^{scene},G_t^{task},M_t)
\]

- \(G_t^{scene}\): object, fixture, part, robot으로 구성된 계층적 scene graph
- \(G_t^{task}\): instruction부터 primitive까지 내려가는 계층적 task graph
- \(M_t\): scene node와 task node를 연결하는 grounding matrix

Current graph-token과 predicted-future graph-token의 데이터 흐름은 다음과 같다.

```text
Current graph-token:
    G_t
      -> hierarchical graph-token encoder
      -> K graph tokens
      -> VLA
      -> action sequence

Predicted-future graph-token:
    observation O_t + instruction I + G_t
      -> frozen world model
      -> predicted graph G_hat_(t+Δ)
      -> future graph-token adapter
      -> K graph tokens
      -> VLA
      -> action sequence
```

현재 25-token 실험에서는 \(K=25\)다. 25는 graph node 수가 아니라, 가변 크기의
graph 전체를 VLA에 전달하기 위해 사용하는 고정 개수의 요약 token 수다.

## 2. 예시: PrepareCoffee

### 2.1 Scene graph 예시

```text
kitchen
├── robot
├── cabinet
│   ├── door
│   └── handle
├── coffee machine
│   ├── button
│   └── spout
└── mug
```

동작이 진행되면 hierarchy뿐 아니라 interaction/spatial connectivity와 node
상태가 변한다.

```text
초기:
    cabinet -> mug
    mug.held = 0
    mug.placed = 0

mug를 잡은 뒤:
    robot -> mug
    mug.held = 1
    mug.affected = 1

mug를 machine 아래 놓은 뒤:
    coffee_machine -> mug
    robot -> mug 연결 해제
    mug.held = 0
    mug.placed = 1
```

여기서 `cabinet -> mug`, `robot -> mug`, `coffee_machine -> mug`는 현재 tensor
표현에서는 우선 adjacency로 저장된다. 관계 label이 각각 `inside`, `holding`,
`under-spout`라는 사실을 graph-token encoder에 별도의 typed edge embedding으로
입력하지는 않는다.

### 2.2 Task graph 예시

```text
Prepare coffee                                  instruction, level 0
└── kitchen manipulation                       activity, level 1
    └── Prepare coffee                          composite, level 2
        ├── Pick up mug                         atomic, level 3
        │   └── Grasp mug                       primitive, level 4
        ├── Place mug at coffee machine         atomic, level 3
        │   └── Put mug under spout             primitive, level 4
        └── Start coffee machine                atomic, level 3
            └── Press button                    primitive, level 4
```

각 task node는 semantic feature 외에 `pending`, `active`, `completed` 등의 진행
상태를 갖는다. 예를 들어 `Put mug under spout`가 현재 primitive라면 scene–task
grounding은 다음 연결을 나타낸다.

```text
scene/mug   <-> task/Put mug under spout
scene/spout <-> task/Put mug under spout
scene/mug   <-> task/Place mug at coffee machine
```

## 3. Graph 저장 형식

Episode별 graph cache는 압축 NumPy 파일인 `.npz`로 저장한다.

```text
outputs/independent_wm_cache_all/<Task>/episode_XXXXXX.npz
```

그래프는 JSON node/edge 목록이 아니라 학습에서 바로 배치화할 수 있는 padded
tensor로 저장된다.

| Cache key | 일반적인 shape | 의미 |
|---|---:|---|
| `observation_tokens` | `[T,4,512]` | 카메라 3개와 proprio token 1개 |
| `instruction_tokens` | `[1,512]` | instruction semantic token |
| `scene_nodes` | `[T,32,521]` | 시점별 scene node feature |
| `scene_adj` | `[T,32,32]` | scene node connectivity |
| `scene_types` | `[32]` | scene/agent/object/fixture/part type |
| `scene_mask` | `[32]` | 실제 scene node와 padding 구분 |
| `task_static_nodes` | `[32,513]` | task semantic feature와 level |
| `task_status` | `[T,32,4]` | task node의 시간별 진행 상태 |
| `task_adj` | `[32,32]` | task hierarchy와 순서 connectivity |
| `task_types` | `[32]` | instruction/activity/composite/atomic/primitive |
| `task_mask` | `[32]` | 실제 task node와 padding 구분 |
| `grounding` | `[T,32,32]` | scene–task grounding |
| `target_index` | `[T]` | WM prediction target waypoint |
| `target_valid` | `[T]` | 유효한 graph transition 표시 |

여기서 \(T\)는 모든 비디오 frame 수가 아니라, subtask 또는 graph 상태가 의미 있게
변하는 waypoint 수다.

### 3.1 Padding

Episode마다 node 수가 다르므로 최대 32개의 slot을 사용한다. 실제 scene node가
16개라면:

```text
scene_nodes[0:16]  = 실제 node
scene_nodes[16:32] = zero padding

scene_mask =
    [1, 1, ..., 1, 0, 0, ..., 0]
     <--- 16 --->  <--- padding --->
```

따라서 cache의 `32`는 실제 node 수가 아니라 최대 slot 수다.

### 3.2 Scene node feature

각 scene node feature는 521차원이다.

```text
0:512     node label의 semantic embedding
512       hierarchy level
513       현재 task와 관련된 node인지
514       held/grasped
515       placed
516       opened
517       closed
518       activated/pressed/turned-on
519       approached/navigated
520       이전 task에 의해 affected 되었는지
```

예를 들어 `mug`의 semantic embedding은 유지되지만, mug를 잡고 옮기는 동안
`active`, `held`, `placed`, `affected` channel이 시간에 따라 달라진다.

### 3.3 Task node feature

각 task node feature는 517차원이다.

```text
0:512     task 문장의 semantic embedding
512       hierarchy level
513:517   진행 상태 4차원
```

Cache에서는 공간을 줄이기 위해 고정 정보와 시간 변화 정보를 분리한다.

\[
X_t^{task}
=
[\text{task\_static\_nodes};\text{task\_status}_t]
\in \mathbb{R}^{32\times517}
\]

### 3.4 Edge 저장과 현재 한계

현재 graph에는 서로 역할이 다른 세 종류의 edge가 있다.

| Edge 종류 | 저장 tensor | 연결 대상 | 시간 변화 | 현재 의미 |
|---|---|---|---|---|
| Scene edge | `scene_adj[t,i,j]` | scene node \(i\rightarrow j\) | O | 계층, 공간, 소유·상호작용 관계 |
| Task edge | `task_adj[i,j]` | task node \(i\rightarrow j\) | 보통 X | task 분해 구조와 실행 순서 |
| Grounding edge | `grounding[t,i,k]` | scene node \(i\leftrightarrow\) task node \(k\) | O | 현재 task가 참조하는 물체·fixture |

Scene/task 내부 connectivity는 각각 adjacency matrix로 저장한다.

\[
A_S\in\{0,1\}^{N_S\times N_S},\qquad
A_T\in\{0,1\}^{N_T\times N_T}
\]

행렬의 첫 번째 node 축은 source, 두 번째 node 축은 destination이다.

```text
scene_adj[t, i, j] = 1
    -> 시점 t에 scene node i에서 node j로 directed edge가 존재

task_adj[i, j] = 1
    -> task node i에서 하위/후속 task node j로 directed edge가 존재

grounding[t, i, k] = 1
    -> scene node i가 시점 t의 task node k를 수행하는 데 관련됨
```

예를 들어 node 순서가 `[coffee_machine, button, spout, mug]`라면:

```text
coffee_machine -> button = 1
coffee_machine -> spout  = 1
mug -> spout             = 1  # under-spout 관계

scene_adj =
[[1, 1, 1, 0],
 [0, 1, 0, 0],
 [0, 0, 1, 0],
 [0, 0, 1, 1]]
```

대각선의 `1`은 self-loop다. 이것은 실제 물리 관계라기보다 message passing 중
각 node가 자기 정보를 보존하기 위한 연결이다. Padding node가 포함된 행과 열은
`scene_mask` 또는 `task_mask`로 제거되어 메시지 계산에 참여하지 않는다.

Grounding은 scene/task 내부 edge와 분리된 이분 그래프 행렬이다. 예를 들어 현재
primitive가 `Put kettle on stove`라면:

```text
grounding[kettle, Put kettle on stove] = 1
grounding[stove,  Put kettle on stove] = 1
```

이 연결을 이용해 해당 task node의 표현을 kettle과 stove scene node에 주입한다.
즉 grounding은 시각화용 선만이 아니라 WM과 graph-token encoder가 task 관련
scene entity를 결합할 때 사용하는 실제 입력이다.

`GraphBatch`로 변환할 때 edge feature tensor는 `[B,N,N,6]`으로 만들지만, 현재
독립 WM adapter에서는 첫 channel만 adjacency로 채운다.

```text
edge_features[..., 0]   = adjacency
edge_features[..., 1:6] = 0
```

따라서 현재 구현은 edge의 존재와 방향을 사용하지만 다음 relation들을 완전한
별도 type으로 구분하여 전달하지 않는다.

```text
part_of, contains, inside, on, under, near, holding, touching
```

Node의 semantic/state feature를 통해 관계 의미를 간접적으로 추론할 수는 있지만,
relation-aware typed graph encoder는 아니다.

### 3.5 시간에 따른 edge 변화

`scene_adj`와 `grounding`은 timestep마다 저장된다. 관측에서 잠시 보이지 않았다는
이유만으로 persistent object의 edge를 즉시 삭제하지 않고, 추적된 graph 상태를
유지하다가 simulator GT 또는 관계 갱신 조건이 확인될 때 바꾼다.

KettleBoiling의 예시는 다음과 같다.

```text
t0: counter -> kettle = 1
    robot   -> kettle = 0

t1: counter -> kettle = 0
    robot   -> kettle = 1   # grasp 이후

t2: robot   -> kettle = 0
    stove   -> kettle = 1   # placement 이후
```

Current graph-token은 각 시점의 binary edge를 그대로 사용한다. Future 경로에서는
WM이 모든 유효 node pair에 대해 미래 edge 존재 logit을 출력하고, sigmoid 확률이
0.5 이상인 pair를 미래 adjacency로 복원한다.

\[
\hat A_{ij}=\mathbb{1}[\sigma(L_{ij})\ge 0.5]
\]

따라서 WM은 단순한 edge 변화량만 출력하는 것이 아니라 미래 시점에 각 directed
edge가 존재할지를 pairwise binary classification으로 예측한다. 현재 출력 head는
`inside`, `holding`, `on` 같은 relation class를 별도로 분류하지 않는다.

## 4. Current graph-token VLA 입력

Current 조건은 WM을 사용하지 않고 현재 graph \(G_t\)를 직접 token화한다.

\[
G_t\rightarrow Z_t^G\rightarrow\text{VLA}
\]

### 4.1 Node projection

Scene/task node를 공통 hidden dimension 256으로 projection한다.

\[
H_S^0=W_SX_S,\qquad H_T^0=W_TX_T
\]

```text
scene: [B,32,521] -> Linear(521,256) -> [B,32,256]
task:  [B,32,517] -> Linear(517,256) -> [B,32,256]
```

### 4.2 Adjacency message passing

각 node는 adjacency로 연결된 이웃 node의 평균 representation을 받는다.

\[
\bar h_i=
\frac{\sum_j A_{ij}h_j}
{\max(1,\sum_j A_{ij})}
\]

\[
h_i'=
\operatorname{LayerNorm}
\left(h_i+\operatorname{MLP}([h_i;\bar h_i])\right)
\]

예를 들어 `coffee_machine -> button`과 `coffee_machine -> spout`가 연결되어 있으면
coffee machine representation에 button과 spout의 정보가 반영된다.

이것이 현재 VLA 경로에서 edge를 사용하는 지점이다. Edge 자체를 별도 token으로
넣지 않고, adjacency에 따른 이웃 정보를 node representation에 섞는다.

### 4.3 Scene–task grounding 주입

Grounding matrix \(M\)으로 task representation을 scene node에 주입한다.

\[
\widetilde H_S =
H_S+
\frac{MH_T}{\max(1,\sum_jM_{ij})}
\]

따라서 동일한 `mug` node라도 현재 task가 `grasp mug`인지 `put mug under spout`인지에
따라 다른 task-conditioned representation을 갖게 된다.

### 4.4 Learned-query pooling

유효한 scene/task node만 합친 뒤 \(K\)개의 학습 가능한 query가 전체 node 집합에
cross-attention을 수행한다.

\[
Z_G=
\operatorname{Proj}
\left(
\operatorname{MHA}
(Q_K,[\widetilde H_S;H_T],[\widetilde H_S;H_T])
\right)
\]

25-token 실험의 tensor 흐름은 다음과 같다.

```text
valid scene/task nodes: [B,Ns+Nt,256]
learned queries:        [B,25,256]
                 |
          cross-attention
                 v
pooled graph:           [B,25,256]
                 |
      Linear(256, observation_dim)
                 v
VLA graph tokens:       [B,25,observation_dim]
```

KettleBoiling 설정에서 `observation_dim=969`이므로 최종 입력은 `[B,25,969]`이다.

25개의 token은 25개의 node와 일대일로 대응하지 않는다. 각 query가 모든 유효
node를 attention하여 graph의 서로 다른 요약을 학습한다. 특정 token을 명시적으로
`mug token`, `button token`으로 고정하지 않는다.

### 4.5 Edge가 VLA에 전달되는 방식

현재 edge 경로를 정확히 표현하면 다음과 같다.

```text
binary scene/task adjacency
        |
        v
neighbor message aggregation
        |
        v
edge context가 섞인 node representation
        |
        v
25 learned-query graph tokens
        |
        v
VLA condition sequence
```

VLA에 별도 edge token이나 edge adjacency matrix를 직접 전달하지 않는다. 따라서
VLA가 받는 최종 `[B,25,969]` tensor만으로 명시적인 원래 graph topology를 복원할
수 있다고 보장할 수 없다.

## 5. World model 입력

독립 WM의 입력 계약은 다음과 같다.

\[
(O_t,I,G_t^{scene},G_t^{task},M_t,h)
\rightarrow\text{WM}
\]

- \(O_t\): observation token `[B,O,512]`
- \(I\): instruction token `[B,L,512]`
- \(G_t^{scene}\): 현재 scene `GraphBatch`
- \(G_t^{task}\): 현재 task `GraphBatch`
- \(M_t\): 현재 scene–task grounding `[B,N_S,N_T]`
- \(h\): prediction horizon ID

Candidate action은 입력하지 않는다.

`GraphBatch`는 다음 tensor를 갖는다.

```text
node_features : [B,N,D]
edge_features : [B,N,N,6]
adjacency     : [B,N,N]
node_types    : [B,N]
node_mask     : [B,N]
```

### 5.1 먼저 구분해야 하는 두 가지 graph 표현

WM 내부에는 서로 다른 두 표현이 공존한다.

1. **해석 가능한 graph tensor**: 521/517차원 node feature, adjacency,
   grounding처럼 cache와 시각화에서 볼 수 있는 표현
2. **WM hidden state**: 입력 graph와 영상·instruction을 결합한 512차원 latent
   representation

WM은 graph를 문자열이나 새 node 목록으로 생성하지 않는다. 기존 node slot을
hidden state로 변환해 reasoning한 뒤, 다시 원래 feature 공간의 변화량과 edge
존재 확률을 출력한다.

전체 흐름은 다음과 같다.

```text
해석 가능한 current graph G_t
  scene nodes [B,32,521]   task nodes [B,32,517]
  adjacency / grounding / masks
                     |
                     | Linear projection + type/modality embedding
                     v
WM hidden representation [B,node,512]
                     |
     camera/instruction Transformer fusion
     task/scene/grounding message passing
                     |
                     v
예측 heads
  node delta / edge logits / affected logits / grounding logits
                     |
                     v
해석 가능한 predicted graph G_hat_(t+Δ)
```

따라서 512차원 hidden state 자체가 최종 graph는 아니다. 이것은 graph의 미래
상태를 예측하기 위한 WM 내부 표현이다.

### 5.2 입력 projection과 multimodal fusion

Scene node, task node, observation, instruction을 hidden size 512로 projection하고
modality embedding을 더한 뒤 하나의 sequence로 결합한다.

```text
scene node:       [B,32,521] -- Linear(521,512) --+
task node:        [B,32,517] -- Linear(517,512) --+
camera/proprio:   [B, 4,512] -- Linear(512,512) --+--> concatenate
instruction:      [B, 1,512] -- Linear(512,512) --+

sequence: [scene_1 ... scene_32 |
           task_1  ... task_32  |
           observation_1 ... observation_4 |
           instruction]
                         |
                  Transformer 8 layers
                         |
     context-conditioned scene/task hidden states
```

각 token에는 scene/task/observation/instruction을 구분하는 modality embedding을
더한다. Scene/task node에는 별도로 node type embedding도 더한다. Padding node와
유효하지 않은 observation/instruction token은 mask로 attention에서 제외한다.

Transformer는 graph adjacency로 제한된 attention이 아니다. 이 단계에서는 모든
유효 modality token이 서로 정보를 교환한다. 예를 들어 kettle node는 세 카메라
관측, instruction, stove node 문맥을 모두 받을 수 있다. 명시적인 graph 구조는
그다음 message-passing 단계에서 다시 적용한다.

### 5.3 Task hierarchy message passing

Task adjacency와 task edge feature로 계층 관계를 따라 message passing을 수행한다.

\[
m_{ij}^{task}
=
\operatorname{MLP}
([h_i^{task},h_j^{task},e_{ij}^{task}])
\]

Task state는 GRU update로 갱신된다. 이를 통해 primitive node가 atomic/composite
상위 node 문맥을 받을 수 있다.

구현상 `task_adj[source,destination]=1`인 source들의 message를 destination별로
평균낸 뒤 destination hidden state를 갱신한다.

\[
\bar m_j^{task}
=
\frac{\sum_i A^{task}_{ij}m_{ij}^{task}}
{\max(1,\sum_i A^{task}_{ij})}
\]

\[
h_j^{task}\leftarrow
\operatorname{GRU}(\bar m_j^{task},h_j^{task})
\]

Self-loop가 있으므로 연결된 상위/하위 문맥뿐 아니라 node 자신의 정보도 갱신에
포함된다.

### 5.4 Task–scene grounding 정보 교환

Grounding edge를 따라 현재 task 정보를 관련 scene node에 더한다.

```text
Put mug under spout
    |                  |
    v                  v
  mug node          spout node
```

Scene node \(i\)에 grounding된 task hidden state들의 평균을 더한다.

\[
h_i^{scene}
\leftarrow h_i^{scene}
+
\frac{\sum_kM_{ik}h_k^{task}}
{\max(1,\sum_kM_{ik})}
\]

코드에서는 이 주입을 task hierarchy 갱신 전후에 수행한다. 따라서 scene node는
초기 task 문맥과 계층 message passing으로 갱신된 task 문맥을 모두 받는다.

예를 들어 `Put kettle on stove`가 active이고 kettle/stove에 grounding되어 있다면,
두 scene node가 같은 시각 특징을 유지하더라도 현재 task에 특화된 서로 다른
hidden representation을 갖게 된다.

### 5.5 Scene message passing

Scene graph에서는 다음 message를 계산한다.

\[
m_{ij}^{scene}
=
\operatorname{MLP}
([h_i^{scene},h_j^{scene},e_{ij}^{scene}])
\]

현재 전체 RoboCasa WM 설정에서는 scene message passing을 4회 수행한다. 이 경로는
edge feature를 명시적으로 message 함수에 넣는다는 점에서 Current VLA graph-token
encoder보다 edge 처리 구조가 더 강하다. 다만 현재 cache edge feature가 대부분
binary adjacency만 포함하므로 relation type 정보는 제한적이다.

Scene message도 task message와 마찬가지로 source \(i\)에서 destination \(j\)로
모은 뒤 destination별 평균을 계산하고 GRU로 갱신한다. 이 과정을 4회 반복하므로
직접 연결되지 않은 node도 여러 hop을 거쳐 문맥을 받을 수 있다.

```text
kitchen -> stove -> burner

1회 message passing: burner가 stove 문맥을 받음
2회 message passing: burner가 stove를 경유한 kitchen 문맥도 받을 수 있음
```

### 5.6 Horizon embedding

WM은 단순히 영상의 바로 다음 raw frame을 예측하지 않는다. Cache가 정의한
“다음 의미 있는 graph waypoint”를 예측하며, horizon ID는 다음 세 경우를 구분한다.

```text
h=0: 의미 transition 1개 뒤
h=1: 의미 transition 2개 뒤
h=2: 의미 transition 4개 뒤
```

Horizon embedding도 scene/task hidden state에 더해진다. 따라서 동일한
\((O_t,I,G_t)\)라도 요청 horizon에 따라 다른 미래 graph를 출력할 수 있다.

## 6. World model 출력

WM은 JSON graph 전체를 문자열로 생성하지 않는다. 기존의 persistent node slot에
대한 node 변화량과 relation logits을 출력한다.

\[
\text{WM output}=
(\Delta\hat X_S,L_S,C_S,
 \Delta\hat X_T,L_T,C_T,L_M)
\]

| 출력 | 의미 |
|---|---|
| \(\Delta\hat X_S\) | scene node feature 변화량 |
| \(L_S\) | 미래 scene edge 존재 logit |
| \(C_S\) | 영향받을 scene node logit |
| \(\Delta\hat X_T\) | task node feature 변화량 |
| \(L_T\) | 미래 task edge 존재 logit |
| \(C_T\) | 영향받을 task node logit |
| \(L_M\) | 미래 scene–task grounding logit |

미래 node feature는 residual 방식으로 복원한다.

\[
\hat X_{S,t+\Delta}=X_{S,t}+\Delta\hat X_S
\]

\[
\hat X_{T,t+\Delta}=X_{T,t}+\Delta\hat X_T
\]

미래 edge와 grounding은 확률을 threshold하여 복원한다.

\[
\hat A_{S,t+\Delta}
=\mathbb{1}[\sigma(L_S)\geq0.5]
\]

\[
\hat A_{T,t+\Delta}
=\mathbb{1}[\sigma(L_T)\geq0.5]
\]

\[
\hat M_{t+\Delta}
=\mathbb{1}[\sigma(L_M)\geq0.5]
\]

### 6.1 각 출력 head가 계산하는 것

WM hidden state에서 다음 head를 병렬로 계산한다.

```text
scene hidden h_i
  -> node_delta_head(h_i)            : [B,Ns,521]
  -> affected_head(h_i)              : [B,Ns]

scene pair [h_i ; h_j]
  -> scene_edge_head([h_i ; h_j])    : [B,Ns,Ns]

task hidden q_k
  -> task_node_delta_head(q_k)       : [B,Nt,517]
  -> task_affected_head(q_k)         : [B,Nt]

task pair [q_k ; q_l]
  -> task_edge_head([q_k ; q_l])     : [B,Nt,Nt]

scene/task pair [h_i ; q_k]
  -> grounding_head([h_i ; q_k])     : [B,Ns,Nt]
```

`affected`는 별도 graph node 상태가 아니라, 해당 node 또는 연결 edge가 미래에
바뀌는지를 예측하는 보조 학습 신호다. 변화가 희소한 상황에서 WM이 모든 출력을
“변화 없음”으로 만드는 것을 막는 역할을 한다.

### 6.2 학습 target과 loss

Node head는 미래 절대값 대신 GT 변화량을 학습한다.

\[
\Delta X^{GT}=X_{t+\Delta}^{GT}-X_t
\]

\[
\mathcal L_{node}
=\operatorname{MSE}(\Delta\hat X,\Delta X^{GT})
\]

변한 node의 weight는 1.0, 변하지 않은 node는 0.1로 두어 실제 transition을 더
강하게 학습한다. Scene/task edge와 grounding은 binary target이므로 BCE를 쓰며,
positive relation이 희소한 문제를 줄이기 위해 class-balanced positive weight를
적용한다. Self-loop는 edge loss에서 제외한다.

\[
\mathcal L_{WM}
=
\mathcal L_{scene}
+\mathcal L_{task}
+0.5\mathcal L_{grounding}
\]

각 scene/task loss에는 node delta, edge, affected loss가 포함된다.

### 6.3 PrepareCoffee transition 예시

현재 graph가 다음 상태라고 가정한다.

```text
active task: Grasp mug
robot -> mug: 0
mug.held: 0
```

WM이 다음 waypoint를 예측하면 다음 변화량/logit이 나올 수 있다.

```text
Delta mug.held              -> positive
Delta mug.affected          -> positive
edge_logit(robot, mug)      -> positive
affected_logit(mug)         -> positive
task status Grasp mug       -> active에서 completed 방향
task status Put mug...      -> pending에서 active 방향
```

복원된 predicted graph는 다음 의미 상태를 나타낸다.

```text
active task: Put mug under spout
robot -> mug: 1
mug.held: 1
```

현재 WM은 persistent entity slot을 가정하므로 기존 node의 상태와 관계를 바꾸는 데
적합하다. 반면 완전히 새로운 object의 등장이나 기존 node 삭제를 직접 생성하는
node birth/death decoder는 아직 없다.

## 7. Predicted-future graph를 VLA token으로 변환

Future 경로에서는 WM을 먼저 frozen 상태로 실행한다.

```text
O_t + I + G_t
       |
       v
 frozen WM
       |
       v
predicted scene/task node delta, edge logits, grounding logits
       |
       v
G_hat_(t+Δ)
```

WM이 예측한 node는 각각 512차원 future latent token으로 projection된다.

```text
predicted scene nodes -> scene projection -> scene latent tokens
predicted task nodes  -> task projection  -> task latent tokens
```

예측 grounding을 이용해 task latent를 scene latent에 다시 주입한다. 내부 tokenizer는
`[summary, scene nodes, task nodes]` 형식을 만들지만, VLA 입력 직전에는 summary를
제외한 predicted node token을 동일한 \(K\)개의 learned query로 다시 pooling한다.

```text
variable predicted node tokens: [B,Ns+Nt,512]
                           |
                  25-query attention
                           v
future graph summary:      [B,25,512]
                           |
            Linear(512, observation_dim)
                           v
VLA future graph tokens:   [B,25,observation_dim]
```

여기서 현재 구현상 중요한 구분이 있다.

- **Future node delta**: 복원한 future scene/task node에 반영되어 VLA token 생성에
  직접 사용된다.
- **Future grounding logits**: sigmoid의 soft grounding으로 task latent를 scene
  latent에 주입하므로 VLA token 생성에 직접 사용된다.
- **Future scene/task edge logits**: WM loss와 graph metric, 해석 가능한 graph
  복원·시각화에는 사용되지만, 현재 `FrozenWorldModelGraphTokenizer`는 예측
  adjacency로 추가 message passing을 하지 않는다. 따라서 최종 VLA token에는
  별도의 predicted-edge 경로로 직접 들어가지 않는다.

즉 현재 future token은 “WM이 예측한 모든 graph tensor를 다시 graph encoder에
통과시킨 결과”가 아니라, **예측 node feature와 soft grounding을 pooling한
representation**이다. Edge 정보는 WM이 current graph를 reasoning할 때 hidden
state에 반영되고 edge prediction으로 supervise되지만, 예측된 edge matrix 자체는
VLA tokenization 단계에서 재사용되지 않는다.

Current와 Future의 최종 VLA graph-token shape은 동일하다.

| 조건 | Token의 graph source | 최종 shape |
|---|---|---:|
| Current | simulator/current \(G_t\) | `[B,25,d_obs]` |
| Predicted Future | frozen WM의 predicted node + soft grounding | `[B,25,d_obs]` |

## 8. Diffusion VLA에서의 사용

Graph token은 별도의 action head로 전달되는 것이 아니라 기존 observation condition
sequence 뒤에 붙는다.

```text
기존 VLA:
    [O_(t-1), O_t]

25-token graph VLA:
    [O_(t-1), O_t, Z_G^1, Z_G^2, ..., Z_G^25]
```

KettleBoiling 설정의 observation step이 2개이므로 graph를 붙인 condition 길이는
27이다. Diffusion timestep token까지 포함하면 Transformer 내부 조건 길이는
28이다. Action horizon과 action representation은 바뀌지 않는다.

## 9. Current와 Future의 비교

```text
Current:
    current nodes + binary adjacency + current grounding
      -> message passing
      -> 25 current graph tokens
      -> VLA

Future:
    observation + instruction
    + current nodes + edge features + grounding
      -> frozen WM
      -> predicted node deltas + predicted edge/grounding logits
      -> predicted future nodes + soft future grounding
      -> 25 future graph tokens
      -> VLA
```

두 VLA 조건 모두 최종적으로 명시적인 edge token을 받지 않는다. 차이는 Future
경로에서는 WM이 current edge를 이용해 message passing하고 future edge도 보조
target으로 예측하지만, 실제 VLA token은 predicted node와 grounding을 중심으로
만든다는 점이다.

## 10. 현재 edge 처리의 정확한 해석

| 단계 | Node 사용 | Edge connectivity 사용 | Typed edge 사용 | Edge token 사용 |
|---|---:|---:|---:|---:|
| Current graph-token encoder | O | O | X | X |
| Independent WM 입력/추론 | O | O | 구조는 지원하지만 cache 정보가 제한적 | X |
| WM 출력 | node delta 예측 | edge 존재 logit 예측 | relation class별 예측은 아님 | 해당 없음 |
| Future VLA tokenizer | predicted node 사용 | current edge 문맥은 node에 간접 반영; predicted adjacency는 미사용 | X | X |
| VLA condition | 25개 요약 token 사용 | 별도 adjacency 입력 없음 | X | X |

따라서 현재 방식은 “edge를 사용하지 않는다”가 아니라 다음과 같이 표현하는 것이
정확하다.

> Current VLA는 binary adjacency를 node message passing에 사용하지만, typed edge를
> 별도 token으로 VLA에 전달하지 않는다. Independent WM은 edge-aware message
> function과 future edge prediction head를 갖지만, 현재 cache는 풍부한 relation
> type을 충분히 제공하지 않는다.

## 11. 권장 relation-aware 확장

후속 실험에서는 edge를 다음과 같이 명시적으로 저장하는 것이 적합하다.

```text
edge feature =
[
    relation-type embedding,
    direction,
    confidence,
    observed/persistent flag,
    edge age,
    relative position/distance
]
```

관계 vocabulary 예시는 다음과 같다.

```text
hierarchy:   contains, part_of
spatial:     inside, on, under, near, left_of, right_of
interaction: holding, touching, approaching
task:        decomposes_to, precedes
cross-graph: grounds, target_of
```

VLA에서 edge 효용을 공정하게 검증하려면 전체 token budget을 25로 고정한 다음
다음 두 조건을 비교할 수 있다.

```text
기존:
    25 node-summary graph tokens

relation-aware:
    17 node-summary tokens
    + 8 salient typed-edge tokens
```

이 비교는 condition 길이를 동일하게 유지하면서, 명시적인 edge 정보가 action
success rate에 기여하는지 검증할 수 있다.
