# Research design

## Hypothesis

RoboCasa의 scene–task graph transition은 action에 대해 국소적이다. 전체 graph를
동일하게 encoding하는 모델보다 action-relevant context를 선택하고 sparse delta를
예측하는 모델이 계산 효율, long-horizon rollout, unseen-task generalization에서
유리하다는 가설을 검증한다.

## State and causal factorization

물리 scene transition과 task progress를 구분한다.

\[
\hat G_{t+1}^{S}=W_S(G_t^S,a_t)
\]

\[
\hat X_{t+1}^{T}=W_T(G_t^T,X_t^T,\operatorname{Predicates}(\hat G_{t+1}^{S}))
\]

저수준 action과 완전한 scene state가 주어지면 task label이 물리 법칙을 바꾸지 않는다.
따라서 task-conditioned scene dynamics의 효과는 partial observability 및 고수준
action 조건에서 별도 ablation으로 검증한다.

## Open-vocabulary observation graph

배포 시 scene ontology는 simulator fixture registry가 아니라 관측에서 생성한다.

1. instruction noun phrase와 domain-generic kitchen vocabulary로 open-vocabulary
   detector를 query한다.
2. class-agnostic segmentation proposal을 추가해 query에 없는 물체도 `unknown`으로
   유지한다.
3. detection은 camera-local node로 만들고 bbox/mask/depth/source/confidence를
   provenance로 저장한다.
4. multi-view calibration, depth, appearance와 temporal consistency가 충분할 때만
   persistent entity track으로 병합한다.
5. spatial relation은 관측 가능한 2D relation과 추정된 3D relation을 구분하며,
   relation마다 confidence와 estimator source를 저장한다.
6. task step은 문자열 의미 유사도로 observation node에 soft-grounding한다.

Open vocabulary는 “query 없이 모든 의미 범주를 발견”한다는 뜻이 아니다. 따라서
instruction query만 쓰지 않고 generic vocabulary와 unknown proposal 경로를 함께
사용한다. Qwen3-VL adapter는 현재 artifact 생성용 discovery baseline이며,
정량 실험에서는 score가 보정되는 detector와 video segment tracker로 교체한다.

## Selection semantics

두 집합을 구분한다.

- update set: delta를 실제로 출력할 node/edge
- context set: update 예측에 필요한 parent, neighbor, grounded task node

초기 모델은 learned relevance score의 top-k를 context로 읽고, ground-truth graph
change mask로 selector를 직접 학습한다. 중요한 node 누락 여부는 affected recall로
측정한다.

## Required baselines

- full-graph world model
- random subgraph selector
- heuristic action-target k-hop selector
- learned selector
- scene-only versus scene–task
- delta decoder versus direct next-graph decoder

## Metrics

- affected-node recall@k
- changed node attribute MAE
- unchanged node false-update magnitude
- edge add/delete/type precision, recall, F1
- task-status accuracy
- graph constraint violation rate
- 1/5/10/20-step rollout error
- downstream planning success
