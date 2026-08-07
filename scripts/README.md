# Script layout

- `data/`: RoboCasa rendering, decoding, camera caches, and proprioception extraction
- `graph/`: scene/task graph construction, grounding, fusion, and cache export
- `train/`: world-model and VLA training orchestration
- `eval/`: closed-loop, graph-quality, detection, and model evaluation
- `utils/`: checkpoint conversion and one-time experiment preparation

Current PrepareCoffee experiment entry points:

- `train/run_preparecoffee_diffusion_ablation.sh`
- `eval/eval_preparecoffee_diffusion.sh`
- `train/select_train_eval_preparecoffee_future_fair.sh`
