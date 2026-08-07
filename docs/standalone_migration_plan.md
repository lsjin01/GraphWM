# Standalone migration plan

## Objective

`graph_world_model` must reproduce graph construction, world-model training,
graph-conditioned VLA training, and closed-loop evaluation without importing
code or test data from `future_inverse_dynamics`.

External datasets and simulators remain external resources, but their locations
must be supplied through configuration or environment variables. They must not
be discovered through `future_inverse_dynamics`.

## Historical freeze rule for the Human300 run

During the baseline/current/future queue, the following files were not moved:

- `scripts/train/`
- `third_party/diffusion_policy/`
- `configs/`
- `outputs/init_checkpoints/`
- `outputs/pretrain_human300_graph_cache/`
- `outputs/pretrain_human300_graph_frame_index/`
- `outputs/pretrain_human300_decoded_cache_10pct/`
- the active tmux session or its environment

That queue is no longer active; the path migration has now been applied.

## Current dependency inventory

### Runtime and evaluation

- `scripts/eval/evaluate_preparecoffee_closed_loop.py`
  imports policy and simulator paths through `future_inverse_dynamics`.
- `scripts/eval/eval_preparecoffee_diffusion.sh`
  sets the diffusion-policy and simulator paths through
  `future_inverse_dynamics`.
- `scripts/data/prepare_robocasa_render_manifest.py`
  uses a `future_inverse_dynamics` RoboCasa checkout as its default.

### Checkpoints and orchestration

- `scripts/train/run_preparecoffee_diffusion_ablation.sh`
- `scripts/train/train_eval_preparecoffee_fair_ablation.sh`
- `scripts/train/train_preparecoffee_remaining_current_variants.sh`

These scripts reference a PrepareCoffee checkpoint stored below
`future_inverse_dynamics`.

### Tests and fixtures

- `tests/test_hierarchical.py`
- `tests/test_gt_task_graph.py`

These tests read an episode graph fixture from `future_inverse_dynamics` and
silently return when it is unavailable. This does not prove standalone
reproducibility.

## Target ownership boundaries

```text
src/graph_world_model/
  graph/          graph schema, hierarchy, temporal state and serialization
  perception/     open-vocabulary detection, tracking and scene grounding
  task/           instruction decomposition, hierarchy and progress
  world_model/    (observation, graph, instruction) -> next graph
  policy/         baseline/current/future graph-token VLA interfaces
  adapters/       RoboCasa and later CALVIN dataset/simulator adapters

third_party/
  diffusion_policy/  the single vendored VLA implementation

tests/fixtures/
  minimal, versioned scene-task graph examples with no external path

checkpoints/manifests/
  model provenance, configuration and SHA256; large weights stay outside Git
```

The core graph and world-model packages must not import RoboCasa. Only the
RoboCasa adapter and closed-loop evaluator may import simulator packages.

## Migration phases

### Phase 0: freeze and record

1. Let the active Human300 queue finish unchanged.
2. Record command line, environment, logs, checkpoints, dataset manifest and
   SHA256 hashes.
3. Preserve the existing entry points until equivalence tests pass.

### Phase 1: internalize fixtures and checkpoint provenance

1. Extract the smallest required frames from `ep000000_graphs.json` into
   `tests/fixtures/`.
2. Make missing fixtures fail rather than silently skip.
3. Copy or register the required PrepareCoffee initialization checkpoint in a
   project-owned artifact location.
4. Add a manifest containing source, architecture, seed, epoch and SHA256.

### Phase 2: remove runtime imports

1. Move the required closed-loop policy interface into
   `graph_world_model.policy`.
2. Use the local `third_party/diffusion_policy` as the only diffusion-policy
   implementation.
3. Resolve RoboCasa and Robosuite from explicit configuration.
4. Replace hard-coded server paths with `GWM_ROOT`, `ROBOCASA_ROOT`,
   `GWM_OUTPUT_ROOT`, and checkpoint manifest entries.

### Phase 3: unify entry points

Provide one configuration-driven path for each operation:

```text
gwm data prepare
gwm graph build
gwm train --condition baseline|current|future
gwm evaluate --condition baseline|current|future
```

All three VLA conditions must share the split, initialization checkpoint, seed,
optimizer, learning-rate schedule, batch size, number of updates, image
pipeline and evaluation seeds. Only graph conditioning may differ.

### Phase 4: standalone verification

Verification must run with `future_inverse_dynamics` absent from `PYTHONPATH`
and unavailable at its original path.

Required checks:

1. package installation in a clean environment;
2. unit and integration tests;
3. one-episode hierarchical scene-task graph construction;
4. world-model forward and checkpoint reload;
5. one-step baseline/current/future VLA training;
6. a short RoboCasa closed-loop rollout;
7. output-schema and numerical-equivalence comparison with the frozen pipeline;
8. dependency audit returning no blocking references.

### Phase 5: cleanup

Only after Phase 4 passes:

1. move superseded scripts to a temporary `legacy/` inventory;
2. verify that documented commands do not use them;
3. archive the migration manifest;
4. delete obsolete scripts and duplicated checkpoints.

## Acceptance criteria

Standalone status is achieved only when:

- no runtime/test file refers to `future_inverse_dynamics`;
- no required command contains a user-specific absolute path;
- all required fixtures and checkpoint manifests are project-owned;
- baseline/current/future smoke tests and checkpoint reloads pass;
- a fresh shell can reproduce the documented minimal pipeline;
- removing `future_inverse_dynamics` does not change the result.
