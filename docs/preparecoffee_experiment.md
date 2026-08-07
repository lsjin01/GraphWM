# PrepareCoffee VLA graph experiment

## Claim

The initial experiment tests whether hierarchical scene–task graph state and
action-conditioned graph prediction improve a VLA policy on the long-horizon
`PrepareCoffee` task. It does not claim multi-task generalization.

## Split

Episodes are grouped by scene layout, never randomly split by frame:

- train: layout/style 1–7
- validation: layout/style 8
- test: unseen layout/style 9–10

The generated manifest is the single source of truth for all four conditions.
No test result is used for checkpoint selection.

## Inputs produced from each replay

```text
RGB_t, instruction, action_t
simulator state_t
  -> hierarchical scene graph G_scene_t
  -> compact task graph G_task_t
  -> combined graph G_t
  -> delta target: G_t --action_t--> G_(t+1)
```

The simulator graph is teacher/evaluation data. The observed graph must be
generated only from RGB, instruction, calibration and temporal memory.

## Required ablation

1. RGB VLA baseline
2. VLA + simulator GT graph (oracle)
3. VLA + observation-derived graph
4. VLA + observation graph + graph world model

All conditions use the same episode split, VLA checkpoint, cameras, optimizer,
training steps, action representation and three random seeds. Added trainable
parameters and inference latency are reported.

## Decision gate

Continue to multi-task experiments when:

- GT graph improves success over the RGB baseline;
- the observation graph retains a meaningful part of that improvement; and
- the world-model condition improves long-horizon or subtask-transition
  failures without relying on simulator-only inputs at test time.
