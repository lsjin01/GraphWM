# Experiment Plan

이 문서는 두 단계 연구 계획을 관리한다. RoboCasa365 GraphWorld-DP를 주
성능 실험으로 사용하고, CALVIN future inverse dynamics는 미래 표현의 유효성과
장기 sequence 일반화를 검증하는 보조 축으로 사용한다. 전체 저장소 구조와
현재 방법은 상위 `README.md`, 정확한 실행 명령은 `docs/runbook.md`를 따른다.

## Phase A: RoboCasa365 GraphWorld-DP

1. 동일 pretrained Diffusion Transformer로 baseline과 graph+world를 학습한다.
2. 단일 seed 폐루프 평가로 효과와 실패 유형을 먼저 확인한다.
3. graph-only, world-only, zero-node, shuffled-node control을 수행한다.
4. 통과한 설정을 공식 composite seen/unseen 16/16 split과 3개 이상 seed로 확장한다.
5. paired rollout seed, task macro/micro success와 95% 신뢰구간을 보고한다.

방법 선택은 새 정책 파일 복제가 아니라 단일 정책 구현의 config mode로 한다.
주장의 gate는 graph+world가 finetuned baseline과 graph control 모두를 공식
폐루프 평가에서 능가하는 것이다.

## Phase B: CALVIN Future Inverse Dynamics

이 문서는 두 단계 연구 계획을 관리한다. RoboCasa365 GraphWorld-DP를 주
성능 실험으로 사용하고, CALVIN future inverse dynamics는 미래 표현의 유효성과
장기 sequence 일반화를 검증하는 보조 축으로 사용한다. 전체 저장소 구조와
현재 방법은 상위 `README.md`, 정확한 실행 명령은 `docs/runbook.md`를 따른다.

## Phase A: RoboCasa365 GraphWorld-DP

1. 동일 pretrained Diffusion Transformer로 baseline과 graph+world를 학습한다.
2. 단일 seed 폐루프 평가로 효과와 실패 유형을 먼저 확인한다.
3. graph-only, world-only, zero-node, shuffled-node control을 수행한다.
4. 통과한 설정을 공식 composite seen/unseen 16/16 split과 3개 이상 seed로 확장한다.
5. paired rollout seed, task macro/micro success와 95% 신뢰구간을 보고한다.

방법 선택은 새 정책 파일 복제가 아니라 단일 정책 구현의 config mode로 한다.
주장의 gate는 graph+world가 finetuned baseline과 graph control 모두를 공식
폐루프 평가에서 능가하는 것이다.

## Phase B: CALVIN Future Inverse Dynamics

## Experiment 0: CALVIN Window Dataset

Create fixed-horizon samples:

```python
sample = {
    "obs_t": image_t,
    "obs_future": image_t_h,
    "proprio_t": proprio_t,
    "proprio_future": proprio_t_h,
    "instruction": language_or_subtask,
    "action_chunk": actions[t:t+h],
    "horizon": h,
}
```

Start with `h = 8`, then run `h = 4, 8, 16`.

## Experiment 1: Direct BC

```text
z_t, g -> a_{t:t+h-1}
```

This is the baseline.

## Experiment 2: Oracle Inverse Dynamics

```text
z_t, z_{t+h}, z_{t+h} - z_t, g, proprio_t, proprio_{t+h}
-> a_{t:t+h-1}
```

This must beat Direct BC before world model work becomes meaningful.

Runnable command:

```bash
cd /data1/miplab/sjLee/future_inverse_dynamics
ROOT=/data1/miplab/sjLee/calvin_debug_dataset scripts/run_h8_direct_vs_oracle.sh
```

The launcher sets `CUDA_VISIBLE_DEVICES=4,5` by default.

Runnable command:

```bash
cd /data1/miplab/sjLee/future_inverse_dynamics
ROOT=/data1/miplab/sjLee/calvin_debug_dataset scripts/run_h8_direct_vs_oracle.sh
```

The launcher sets `CUDA_VISIBLE_DEVICES=4,5` by default.

## Experiment 3: Sanity Checks

```text
No-goal ID:          z_t, z_{t+h} -> action chunk
Shuffled-future ID: z_t, z_wrong, g -> action chunk
```

Expected:

```text
Oracle ID > Direct BC > Shuffled Future
```

## Experiment 4: Future World Model

```text
z_t, g -> z_hat_{t+h}
```

Start with latent MSE plus cosine loss:

```text
L = ||z_hat - z_future||^2 + lambda * (1 - cos(z_hat, z_future))
```

Compare two goal conditioners with identical optimization settings:

```text
embedding: learned embedding of the active subtask
graph:     active node after message passing over the training-set transition graph
```

The graph must be constructed from training segments only. Run the graph model with:

```bash
python scripts/train_cached_future_model.py \
  --cache outputs/calvin_id_segment_pair_h64/calvin_segment_pair_h64_latents.pt \
  --conditioning graph --graph-steps 2 \
  --output-dir outputs/calvin_graph_future_model_h64
```

Required graph ablations keep parameter count fixed:

```bash
--conditioning embedding
--conditioning graph --graph-ablation identity
--conditioning graph --graph-ablation shuffle_nodes
--conditioning graph --graph-ablation none
```

Compare two goal conditioners with identical optimization settings:

```text
embedding: learned embedding of the active subtask
graph:     active node after message passing over the training-set transition graph
```

The graph must be constructed from training segments only. Run the graph model with:

```bash
python scripts/train_cached_future_model.py \
  --cache outputs/calvin_id_segment_pair_h64/calvin_segment_pair_h64_latents.pt \
  --conditioning graph --graph-steps 2 \
  --output-dir outputs/calvin_graph_future_model_h64
```

Required graph ablations keep parameter count fixed:

```bash
--conditioning embedding
--conditioning graph --graph-ablation identity
--conditioning graph --graph-ablation shuffle_nodes
--conditioning graph --graph-ablation none
```

## Experiment 5: Predicted Future ID

```text
z_t, z_hat_{t+h}, z_hat_{t+h} - z_t, g, proprio_t, proprio_{t+h}
-> a_{t:t+h-1}
```

Target:

```text
Oracle ID > Predicted Future ID > Direct BC
```

If the result is:

```text
Oracle ID > Direct BC > Predicted Future ID
```

then the world model quality or distribution shift is the bottleneck.

## Experiment 6: Mixed Future Finetuning

Train inverse dynamics with a mixture:

```text
real future 100%
real future 70%, predicted future 30%
real future 50%, predicted future 50%
```

## Experiment 7: Rollout

Evaluate rollout success after offline metrics look promising.

## Experiment 8: Consistency Replanning

Compare predicted future latent to the latent reached after executing the chunk.
Replan when the distance exceeds a validation-set threshold.

## Evaluation Integrity Requirements

1. Split by annotated segment (`segment_end_index`), never by individual window.
   Fixed-horizon windows overlap and a window-level random split leaks nearly
   identical observations and actions into validation.
2. Construct transition graphs from the training partition only.
3. Fit action and latent normalizers on the training partition only.
4. Use the collision-free sorted task vocabulary stored in cache metadata.
   The legacy 64-bucket hash maps 34 CALVIN tasks to only 28 IDs and is not
   valid for main experiments.
5. Run at least three seeds and report mean, standard deviation, and paired
   per-seed differences against Direct BC.
6. Treat the existing random-CNN cache as pipeline validation, not publishable
   visual representation evidence. Recompute the main table with a fixed,
   pretrained visual backbone or an encoder trained on training observations.
7. Primary metrics are closed-loop CALVIN chain length/success and RoboCasa365
   task success. Offline action MSE is diagnostic and cannot establish policy
   performance on its own.

## Current Evidence Audit (2026-07-20)

- The H64 oracle future improves offline action MSE over Direct BC by only
  0.77%, below the predeclared 5–10% gate.
- The predicted-future 10-sequence CALVIN pilot completes zero tasks.
- Earlier cached train/validation values used window-level random splitting;
  they must be rerun with the grouped split before being quoted.
- The graph-conditioned world-model path now exists and has completed a full
  cache one-epoch smoke run. This proves executability, not superiority.

Therefore no high-performance or state-of-the-art claim is currently supported.
The next valid milestone is a leakage-free, pretrained-encoder, three-seed
Direct BC/oracle-ID/graph-world-model comparison followed by closed-loop rollout.

The supported frozen-backbone cache command is:

```bash
python -m preprocess.calvin.precompute_calvin_latents \
  --root /data1/miplab/sjLee/calvin_official/dataset/task_ABC_D \
  --split training --future-mode segment_pair --horizon 64 --max-windows 0 \
  --encoder dinov2_vits14 \
  --dinov2-repo /home/ubuntu/.cache/torch/hub/facebookresearch_dinov2_main \
  --output outputs/calvin_dinov2_segment_pair_h64/latents.pt
```

The repository path must point to a reviewed, commit-pinned local checkout.
The loader deliberately uses `source="local"` so an experiment never executes
new remote repository code implicitly.

## Evaluation Integrity Requirements

1. Split by annotated segment (`segment_end_index`), never by individual window.
   Fixed-horizon windows overlap and a window-level random split leaks nearly
   identical observations and actions into validation.
2. Construct transition graphs from the training partition only.
3. Fit action and latent normalizers on the training partition only.
4. Use the collision-free sorted task vocabulary stored in cache metadata.
   The legacy 64-bucket hash maps 34 CALVIN tasks to only 28 IDs and is not
   valid for main experiments.
5. Run at least three seeds and report mean, standard deviation, and paired
   per-seed differences against Direct BC.
6. Treat the existing random-CNN cache as pipeline validation, not publishable
   visual representation evidence. Recompute the main table with a fixed,
   pretrained visual backbone or an encoder trained on training observations.
7. Primary metrics are closed-loop CALVIN chain length/success and RoboCasa365
   task success. Offline action MSE is diagnostic and cannot establish policy
   performance on its own.

## Current Evidence Audit (2026-07-20)

- The H64 oracle future improves offline action MSE over Direct BC by only
  0.77%, below the predeclared 5–10% gate.
- The predicted-future 10-sequence CALVIN pilot completes zero tasks.
- Earlier cached train/validation values used window-level random splitting;
  they must be rerun with the grouped split before being quoted.
- The graph-conditioned world-model path now exists and has completed a full
  cache one-epoch smoke run. This proves executability, not superiority.

Therefore no high-performance or state-of-the-art claim is currently supported.
The next valid milestone is a leakage-free, pretrained-encoder, three-seed
Direct BC/oracle-ID/graph-world-model comparison followed by closed-loop rollout.

The supported frozen-backbone cache command is:

```bash
python -m preprocess.calvin.precompute_calvin_latents \
  --root /data1/miplab/sjLee/calvin_official/dataset/task_ABC_D \
  --split training --future-mode segment_pair --horizon 64 --max-windows 0 \
  --encoder dinov2_vits14 \
  --dinov2-repo /home/ubuntu/.cache/torch/hub/facebookresearch_dinov2_main \
  --output outputs/calvin_dinov2_segment_pair_h64/latents.pt
```

The repository path must point to a reviewed, commit-pinned local checkout.
The loader deliberately uses `source="local"` so an experiment never executes
new remote repository code implicitly.

## Architecture Schedule

1. MLP-ID: 4-layer MLP, hidden dim 512 or 1024, GELU, LayerNorm.
2. Transformer-ID: condition tokens plus H learnable action queries.
3. DiT-ID: conditional diffusion over action chunks.

Do not start with DiT. It makes debugging representation and dataset failures
too expensive.

## RoboCasa365 Main Table Protocol

The main table uses the official registry split, not the early six-task
holdout: train world/action models on `composite_seen` (16 tasks), and measure
zero-shot task transfer on `composite_unseen` (16 tasks). All five action heads
share the same world-model checkpoint, optimizer schedule, action capacity,
training episodes, and seeds:

```text
current                  observation only
future                   observation + predicted 1-second future
graph                    observation + task-graph goal tokens
future+graph             observation + future + graph
future+graph+sub          observation + future + graph + boundary subgoal
```

Run seeds 0, 1, and 2 in separate checkpoint directories. Report masked
offline action L1 only as a diagnostic. The primary result is 30 closed-loop
trials per task using identical trial seeds across methods. Report micro
success with Wilson 95% confidence intervals, macro per-task success, paired
win/loss/tie counts, simulator errors, and results separately for the official
seen and unseen task sets. Additionally evaluate the full model with shuffled
and zeroed graph nodes to test whether it uses graph semantics rather than
extra parameters.

The existing artifact-root GraphSeer checkpoints were trained with the legacy
26/6 split and repeated tail padding. They cannot populate the main table.

## RoboCasa365 Main Table Protocol

The main table uses the official registry split, not the early six-task
holdout: train world/action models on `composite_seen` (16 tasks), and measure
zero-shot task transfer on `composite_unseen` (16 tasks). All five action heads
share the same world-model checkpoint, optimizer schedule, action capacity,
training episodes, and seeds:

```text
current                  observation only
future                   observation + predicted 1-second future
graph                    observation + task-graph goal tokens
future+graph             observation + future + graph
future+graph+sub          observation + future + graph + boundary subgoal
```

Run seeds 0, 1, and 2 in separate checkpoint directories. Report masked
offline action L1 only as a diagnostic. The primary result is 30 closed-loop
trials per task using identical trial seeds across methods. Report micro
success with Wilson 95% confidence intervals, macro per-task success, paired
win/loss/tie counts, simulator errors, and results separately for the official
seen and unseen task sets. Additionally evaluate the full model with shuffled
and zeroed graph nodes to test whether it uses graph semantics rather than
extra parameters.

The existing artifact-root GraphSeer checkpoints were trained with the legacy
26/6 split and repeated tail padding. They cannot populate the main table.
