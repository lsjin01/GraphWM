from __future__ import annotations

from pathlib import Path

import torch
from tqdm import tqdm

from graph_world_model.data.robocasa import build_episode_cache


def create_graph_cache(
    data_root: str | Path,
    cache_root: str | Path,
    *,
    tasks: list[str] | None = None,
    max_episodes: int | None = None,
    overwrite: bool = False,
    node_dim: int = 32,
) -> list[Path]:
    data_root, cache_root = Path(data_root), Path(cache_root)
    feature_root = data_root / "features_v2"
    selected_tasks = tasks or sorted(path.name for path in feature_root.iterdir() if path.is_dir())
    outputs: list[Path] = []
    for task in selected_tasks:
        paths = sorted((feature_root / task).glob("episode_*.npz"))
        if max_episodes is not None:
            paths = paths[:max_episodes]
        for feature_path in tqdm(paths, desc=task, unit="episode"):
            label_path = data_root / "gt_labels_v2" / task / feature_path.name
            action_path = data_root / "actions_v2" / task / feature_path.name
            if not (label_path.exists() and action_path.exists()):
                continue
            output = cache_root / task / f"{feature_path.stem}.pt"
            if output.exists() and not overwrite:
                outputs.append(output)
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            cache = build_episode_cache(task, feature_path, label_path, action_path, node_dim)
            temporary = output.with_suffix(".pt.tmp")
            torch.save(cache, temporary)
            temporary.replace(output)
            outputs.append(output)
    return outputs
