# KettleBoiling GR00T Graph-Input Experiment Report (updated 2026-08-11)

## Final 100-seed results

All rows use the same target-split closed-loop seeds, 910000--910099. Confidence
intervals are Wilson 95% intervals. The paired p-value is the two-sided exact
McNemar test against the no-graph baseline on the same seeds.

| Group | Input | Tokens | Success | SR | Wilson 95% CI | Delta vs baseline | Paired p |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | No graph | 0 | 73/100 | **73%** | 63.6--80.7% | -- | -- |
| Variation | Symbolic relational | 17 | 60/100 | **60%** | 50.2--69.1% | -13%p | 0.0410 |
| Variation | Hierarchical multiscale | 25 | 56/100 | **56%** | 46.2--65.3% | -17%p | 0.0095 |
| Variation | Dual-stream gated | 12 | 55/100 | **55%** | 45.2--64.4% | -18%p | 0.0079 |
| Token ablation | Learned-query, 16 tokens | 16 | 55/100 | **55%** | 45.2--64.4% | -18%p | 0.0039 |
| Variation | Temporal delta | 34 | 54/100 | **54%** | 44.3--63.4% | -19%p | 0.0054 |
| Graph Input v2 | Typed nodes | 17 | 53/100 | **53%** | 43.3--62.5% | -20%p | 0.0029 |
| Variation | Active frontier | 14 | 53/100 | **53%** | 43.3--62.5% | -20%p | 0.0029 |
| Token ablation | Learned-query, 4 tokens | 4 | 52/100 | **52%** | 42.3--61.5% | -21%p | 0.0019 |
| Graph Input v2 | Typed relational | 17 | 50/100 | **50%** | 40.4--59.6% | -23%p | 0.00019 |
| Variation | Robust relational | 8 | 46/100 | **46%** | 36.6--55.7% | -27%p | 0.000025 |
| Token ablation | Learned-query, 8 tokens | 8 | 46/100 | **46%** | 36.6--55.7% | -27%p | 0.000042 |

## Experimental protocol

- Task and data: RoboCasa `KettleBoiling`, target composite dataset dated
  `20250814`, containing 228,349 training frames. Scene/task oracle graphs were
  aligned to every current observation through the precomputed graph cache.
- Base policy: the local RoboCasa365 GR00T-N1.5 checkpoint. The language and
  visual backbones were frozen; the projector, diffusion action model, and the
  graph encoder for graph conditions were trainable.
- Training fairness: training seed 17, data seed 17, per-GPU batch 64 on two
  GPUs, no gradient accumulation, 26,760 optimizer steps (15 epochs), BF16/TF32,
  AdamW (`beta1=0.95`, `beta2=0.999`, weight decay `1e-5`), learning rate
  `3e-5`, 5% warmup, and cosine decay. Every reported trained checkpoint reached
  step 26,760.
- Oracle input: the policy received the live graph at timestep t, including
  typed scene nodes, hierarchical task nodes/states, typed scene/task edges, and
  task-to-scene grounding. `temporal_delta` additionally used the previous graph
  at offset five during training and stateful previous graphs during rollout.
- Token budgets: symbolic relational 17, temporal delta 34, active frontier 14,
  dual-stream gated 12, robust relational 8, hierarchical multiscale 25, and the
  learned-query ablation used 4/8/16 tokens.
- Evaluation: one closed-loop rollout per seed on the unseen target split for
  seeds 910000--910099. Each policy used three RGB cameras plus robot state and
  instruction, 16 environment actions per policy call, four denoising steps, and
  the task's full horizon (normally 94 policy calls for a failure).
- Pairing and metric: success rate is successful episodes divided by 100. All
  comparisons use exactly the same environment seeds. Wilson intervals quantify
  rollout uncertainty; exact McNemar tests compare paired success/failure changes
  against the baseline.
- Throughput-only optimization: later shards disabled diagnostic MP4 composition
  and limited each process to four PyTorch CPU threads. Environment rendering,
  policy inputs, model inference, actions, horizons, and success checks were not
  changed. Previously produced diagnostic videos were retained.

## Per-condition settings

| Condition | Short definition |
|---|---|
| Baseline | Standard GR00T input only; no graph encoder or graph tokens. |
| Learned-query 4/8/16 | Encodes the complete scene/task graph and pools it with 4, 8, or 16 learned queries. Only the token budget changes. |
| Typed nodes | Keeps eight scene-node and nine task-node positions as 17 tokens, while disabling graph edges and grounding messages. |
| Typed relational | Uses the same 17 node-token capacity, but enables typed scene/task edges and task-to-scene grounding messages. |
| Symbolic relational | Uses 17 relational node tokens but removes continuous pose dependence, emphasizing symbolic type, hierarchy, state, relations, and grounding. |
| Temporal delta | Concatenates 17 current-graph tokens with 17 graph-difference tokens. Training uses t-5; rollout uses stateful previous graphs. |
| Active frontier | Selects up to 14 tokens around the active and next pending primitives, grounded objects, neighbors, and robot. |
| Dual-stream gated | Pools scene and task graphs separately and gates cross-stream messages; total budget is 12 tokens. |
| Robust relational | Pools the relational graph into eight tokens and applies edge/grounding dropout during training. |
| Hierarchical multiscale | Combines 17 node tokens with three scene-level and five task-level summaries, producing 25 tokens. |

## Interpretation

The no-graph baseline is best at 73%. The strongest graph condition is symbolic
relational at 60%, followed by hierarchical multiscale at 56%. Continuous pose
removal helping the symbolic model suggests that the current geometric encoding
is noisy or difficult to optimize. Adding typed relations did not improve over
typed nodes, and relational dropout hurt. Token count alone is not monotonic:
16 tokens scored 55%, four scored 52%, and eight scored 46%.

These confidence intervals cover rollout-seed uncertainty only. Because all
models were trained with one training seed (17), training-seed uncertainty still
requires repeated training runs.

## Result artifacts

- `outputs/groot_kettleboiling_graph_variations_eval_100/seed_17/summary.json`
- `outputs/groot_kettleboiling_graph_input_v2_eval_100/seed_17/summary.json`
- `outputs/groot_kettleboiling_token_ablation_eval_100/seed_17/summary.json`


## Fine-tuning scope audit

All reported baseline and graph-token checkpoints use the same GR00T action-policy
fine-tuning scope. Their logs record 1.069--1.078 billion trainable parameters out of approximately
2.72--2.73 billion total parameters. The GR00T projector and diffusion/action
policy were fully fine-tuned, while the language and visual backbones remained
frozen. In this report, "full fine-tuning" therefore means full action-policy
fine-tuning, not end-to-end fine-tuning of the language and vision backbones.

| Experiment family | GR00T adaptation | Trainable parameters | Report status |
|---|---|---:|---|
| No-graph baseline | Full projector and diffusion/action-policy fine-tuning | 1,068,806,144 | Included |
| Learned-query 4/8/16 | Full projector and diffusion/action-policy fine-tuning plus graph encoder | 1,074,089,472--1,074,095,616 | Included |
| Typed nodes/relational | Full projector and diffusion/action-policy fine-tuning plus graph encoder | 1,073,323,009 | Included |
| Symbolic, temporal, frontier, dual-stream, robust, hierarchical | Full projector and diffusion/action-policy fine-tuning plus graph encoder | 1,074,897,921--1,077,536,257 | Included |
| Fair full-action V6 | Full projector and diffusion/action-policy fine-tuning plus graph/fusion modules | 1,077,620,514--1,094,323,458 | Included; training in progress |

## Fair full-action V6 retraining

Five graph/fusion conditions are being trained from the same original
`robocasa365_gr00t_n1_5` checkpoint as the 73% baseline. Every condition fully
trains the GR00T projector and diffusion/action policy; language and visual
backbones remain frozen exactly as in the baseline.

| Condition | Graph/fusion setting | Trainable scope | Lane |
|---|---|---:|---|
| R1 | Symbolic relational, residual, dropout 0 | 1,092,216,066 | GPUs 4,5 |
| R2 | Symbolic relational, residual, dropout 0.5 | 1,092,216,066 | GPUs 6,7 |
| R3 | Relative relational, residual, dropout 0.5 | 1,092,216,066 | GPUs 4,5 after R1 |
| R4 | Relative event, residual, dropout 0.5 | 1,094,323,458 | GPUs 6,7 after R2 |
| Action residual | Relative event, bounded action residual 0.1 | 1,077,620,514 | GPUs 4,5 after R3 |

All runs use seed 17, batch 64 per GPU, 26,760 steps, learning rate `3e-5`,
BF16/TF32, the same oracle cache, and final-checkpoint-only retention. Two-step
smoke tests passed for both residual and action-residual full-action paths. R1 and
R2 started at 2026-08-11 15:56 KST. After both lanes complete, all five models
will be evaluated on the paired target-split seeds 910000--910099 across GPUs 6 and 7, then
aggregated against the existing 73/100 baseline.
