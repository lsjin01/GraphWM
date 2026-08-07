# RoboCasa official graph-VLA

## Target protocol

- Backbone: official Diffusion Policy Transformer, initialized from the same Human300 checkpoint.
- Splits: Atomic-Seen (18), Composite-Seen (16), Composite-Unseen (16).
- Evaluation: 50 simulator scenarios per task, binary task success, paired seeds.
- Primary score: mean success over all 50 tasks. Also report each split, 95% paired bootstrap CI, and McNemar test.

## Causal model

```text
three RGB views + proprioception + instruction
                 |                         |
                 +--> graph perceiver --> G_t
                                          |
             frozen independent WM(O_t, I, G_t, horizon)
                                          |
                                      G_future tokens
                                          |
official Diffusion Transformer <--- gated cross-attention ---> action chunk
```

The simulator-state graph is an oracle diagnostic only and must never be used
for the official deployable score. The trained WM predicts relationships among
persistent nodes; the graph perceiver is therefore responsible for online node
detection, tracking, hierarchy, and current relations.

## Fair comparison

Baseline and graph-VLA use the same Human300 initialization, demonstrations,
image augmentation, optimizer, 250k updates, global batch 192, action horizon,
seeds, and evaluation scenarios. The graph branch is the only difference and
its extra parameter count is reported. Run three conditions:

1. vision-only baseline;
2. current predicted graph tokens;
3. WM-predicted future graph tokens.

Oracle current/future GT graphs are reported separately as upper bounds, never
as RoboCasa leaderboard results.

## Local readiness

- Human300 Diffusion checkpoint: available locally.
- Independent WM checkpoint: available locally.
- Raw local dataset: target/composite only (32 tasks).
- Missing for a complete official run: Human300 raw training data, target atomic
  data, and the observation-to-current-graph perceiver trained without simulator GT.

## 3B+ backbone extension

Graph 품질 업그레이드 후에는 소형 Diffusion Policy 결과를 3B 이상 foundation
VLA에서 재검증한다. 엄격한 3B+ 1차 backbone은 실측 3.353B이고 공개 RoboCasa
Human300 checkpoint가 있는 **π0.5**로 정한다. **GR00T N1.5**는 통상 3B급이지만
RoboCasa checkpoint 실측이 2.724B이므로 더 강한 baseline을 가진 보조 검증으로
사용한다. 모델 선택, graph injection 위치 및 paired ablation은
[LARGE_VLA_FEASIBILITY.md](LARGE_VLA_FEASIBILITY.md)에 고정한다.
