# Submission experiment checklist

- [ ] Exact public pretrained-DP evaluation on official 16/16 task split
- [ ] Target-finetuned DP baseline, at least 3 training seeds
- [ ] GraphWorld-DP `plan`, at least 3 training seeds
- [ ] Capacity-matched `zero` and `shuffle_nodes`
- [ ] Graph-only (`use_world_model=false`) ablation
- [ ] World-only control (`use_graph_residual=false`)
- [ ] Paired rollout seeds and at least 30 trials per task
- [ ] Task-macro and episode-micro success with 95% confidence intervals
- [ ] Per-task navigation/manipulation failure taxonomy
- [ ] CALVIN rollout-competent baseline before graph/world-model comparison
- [ ] Versioned configs, checkpoints, evaluator JSON, and experiment manifests
- [ ] Replace every `--` and `[pending]` in the paper only from generated results

The paper claim gate is deliberately stricter than an offline-loss improvement:
the primary method must outperform the fine-tuned DP baseline and both graph
controls in paired closed-loop evaluation.
