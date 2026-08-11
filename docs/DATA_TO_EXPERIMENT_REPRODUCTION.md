# Data-to-experiment reproduction

This repository keeps source code and lightweight dependency patches in Git.
Datasets, decoded frames, graph caches, checkpoints, and videos are generated
locally and are intentionally ignored.

## 1. Restore external implementations

```bash
git clone https://github.com/lsjin01/GraphWM.git graph_world_model
cd graph_world_model
bash scripts/setup/bootstrap_third_party.sh
```

`third_party/THIRD_PARTY.lock` pins the upstream revisions. The bootstrap then
applies `patches/diffusion_policy.patch` and
`patches/diffusion_policy_overlay/`. Historical changes recovered from
`future_inverse_dynamics` are archived in
`legacy/future_inverse_dynamics/patches/` for audit and selective replay.

## 2. Configure relocatable paths

```bash
export GWM_PYTHON=/path/to/python
export ROBOCASA_DATA_ROOT=/path/to/robocasa365
export ROBOCASA_ROOT="$ROBOCASA_DATA_ROOT/code/robocasa"
export ROBOSUITE_ROOT="$ROBOCASA_DATA_ROOT/code/robosuite"
```

All maintained shell entry points obtain these values from
`scripts/lib/paths.sh`; a clone does not require `/data1/miplab/sjLee`.

## 3. Download RoboCasa data

```bash
bash scripts/data/download_robocasa365_all.sh
```

Raw data must remain outside Git. To process one task, point `--dataset` at its
LeRobot directory containing `meta/`, `data/`, `videos/`, and `extras/`.

## 4. Simulator GT replay

```bash
python scripts/data/prepare_robocasa_render_manifest.py \
  --dataset "$DATASET" \
  --output-root "$GWM_OUTPUT_ROOT/robocasa_render/PrepareCoffee" \
  --manifest "$GWM_OUTPUT_ROOT/manifests/preparecoffee.json" \
  --gt-only --num-shards 1

python scripts/data/run_robocasa_render_manifest.py \
  --manifest "$GWM_OUTPUT_ROOT/manifests/preparecoffee.json"
```

This recreates current-state simulator snapshots from `states.npz` and
`model.xml.gz`; MP4 decoding is not required for graph GT.

## 5. Hierarchical scene-task graph GT

PrepareCoffee:

```bash
python scripts/graph/build_preparecoffee_graph_gt.py \
  --raw-root "$GWM_OUTPUT_ROOT/robocasa_render/PrepareCoffee/sim_gt" \
  --dataset "$DATASET" \
  --output-root "$GWM_OUTPUT_ROOT/graph_gt/PrepareCoffee"
```

KettleBoiling uses the same interface:

```bash
python scripts/graph/build_kettleboiling_graph_gt.py \
  --raw-root "$GWM_OUTPUT_ROOT/robocasa_render/KettleBoiling/sim_gt" \
  --dataset "$DATASET" \
  --output-root "$GWM_OUTPUT_ROOT/graph_gt/KettleBoiling"
```

The output contains static scene hierarchy, hierarchical task nodes,
task-scene grounding, and frame-wise node state, dynamic edges, active task,
task state, predicates, and edge/task deltas.

## 6. Compact graph and image caches

```bash
python scripts/cache/build_groot_oracle_graph_cache.py \
  --graph-root "$GWM_OUTPUT_ROOT/graph_gt/PrepareCoffee" \
  --output-root "$GWM_CACHE_ROOT/groot_oracle/PrepareCoffee"

python scripts/data/build_lerobot_decoded_cache.py \
  --dataset "$DATASET" \
  --output "$ROBOCASA_DATA_ROOT/decoded_cache/PrepareCoffee"
```

Graph tensors are small. The decoded RGB cache is optional but removes the
MP4/CPU bottleneck and can be large. Do not commit either cache.

## 7. Train and evaluate

- GR00T fair feasibility pipeline:
  `scripts/train/run_groot_kettleboiling_8gpu_fair_pipeline.sh`
- Diffusion-policy feasibility:
  `scripts/train/run_preparecoffee_diffusion_ablation.sh`
- Independent world model:
  `scripts/train/run_independent_robocasa_base.sh`
- Official RoboCasa evaluation:
  `scripts/eval/run_robocasa365_official_baseline.sh`

Before a long run, execute:

```bash
bash scripts/utils/audit_standalone_dependencies.sh
python -m pytest -q
```

## Git inclusion rule

Commit `src/`, `scripts/`, `configs/`, `docs/`, `tests/`, `patches/`, dependency
locks, and small manifests/templates. Never commit raw datasets, generated GT,
caches, model weights, rollout videos, or experiment outputs.
