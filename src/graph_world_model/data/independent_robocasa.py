"""Cached RoboCasa adapter for the independent scene-task world model."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from graph_world_model.types import GraphBatch, stack_graphs


def _graph(data: dict[str, np.ndarray], prefix: str, frame: int) -> GraphBatch:
    if prefix == "task" and "task_static_nodes" in data:
        static = data["task_static_nodes"]
        status = data["task_status"][frame]
        nodes_array = np.concatenate((static, status), axis=-1)
    else:
        nodes_array = data[f"{prefix}_nodes"][frame]
    nodes = torch.from_numpy(nodes_array).float().unsqueeze(0)
    adjacency_array = data[f"{prefix}_adj"]
    adjacency = torch.from_numpy(
        adjacency_array[frame] if adjacency_array.ndim == 3 else adjacency_array
    ).bool().unsqueeze(0)
    types_array = data[f"{prefix}_types"]
    node_types = torch.from_numpy(
        types_array[frame] if types_array.ndim == 2 else types_array
    ).long().unsqueeze(0)
    mask = torch.from_numpy(data[f"{prefix}_mask"]).bool().unsqueeze(0)
    n = nodes.shape[1]
    edge_features = torch.zeros(1, n, n, 6)
    edge_features[..., 0] = adjacency.float()
    return GraphBatch(nodes, edge_features, adjacency, node_types, mask)


class IndependentRoboCasaDataset(Dataset):
    """Episode-disjoint next-meaningful scene-task graph samples."""

    def __init__(self, root: str | Path, split: str, cache_episodes: int = 4):
        self.root = Path(root)
        self.cache_episodes = cache_episodes
        self._cache: OrderedDict[Path, dict[str, np.ndarray]] = OrderedDict()
        split_mod = {"train": set(range(8)), "val": {8}, "test": {9}}[split]
        # A single-task cache may be flat; all-RoboCasa caches are Task/episode.
        paths = sorted(self.root.rglob("episode_*.npz"))
        self.paths = [p for p in paths if int(p.stem.rsplit("_", 1)[1]) % 10 in split_mod]
        self.samples = []
        for episode_index, path in enumerate(self.paths):
            with np.load(path) as data:
                valid = np.flatnonzero(data["target_valid"])
                goals = data["target_index"]
            self.samples.extend((episode_index, int(frame), int(goals[frame])) for frame in valid)
        if not self.samples:
            raise FileNotFoundError(f"no valid {split} samples under {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def _episode(self, path: Path) -> dict[str, np.ndarray]:
        if path not in self._cache:
            with np.load(path) as data:
                self._cache[path] = {key: data[key] for key in data.files}
            while len(self._cache) > self.cache_episodes:
                self._cache.popitem(last=False)
        self._cache.move_to_end(path)
        return self._cache[path]

    def __getitem__(self, index: int) -> dict:
        episode_index, frame, target = self.samples[index]
        data = self._episode(self.paths[episode_index])
        def advance(current: int) -> int:
            if bool(data["target_valid"][current]):
                return int(data["target_index"][current])
            return current

        target_h2 = advance(target)
        target_h4 = advance(advance(target_h2))
        grounding = torch.from_numpy(data["grounding"]).bool()
        if grounding.ndim == 3:
            current_grounding, target_grounding = grounding[frame], grounding[target]
            target_grounding_h2 = grounding[target_h2]
            target_grounding_h4 = grounding[target_h4]
        else:
            current_grounding = target_grounding = grounding
            target_grounding_h2 = target_grounding_h4 = grounding
        return {
            "observation_tokens": torch.from_numpy(data["observation_tokens"][frame]).float(),
            "instruction_tokens": torch.from_numpy(data["instruction_tokens"]).float(),
            "current_scene": _graph(data, "scene", frame),
            "target_scene": _graph(data, "scene", target),
            "target_scene_h2": _graph(data, "scene", target_h2),
            "target_scene_h4": _graph(data, "scene", target_h4),
            "current_task": _graph(data, "task", frame),
            "target_task": _graph(data, "task", target),
            "target_task_h2": _graph(data, "task", target_h2),
            "target_task_h4": _graph(data, "task", target_h4),
            "grounding": current_grounding,
            "target_grounding": target_grounding,
            "target_grounding_h2": target_grounding_h2,
            "target_grounding_h4": target_grounding_h4,
            "episode": int(self.paths[episode_index].stem.rsplit("_", 1)[1]),
            "task": self.paths[episode_index].parent.name,
            "frame": frame,
            "target_frame": target,
        }


def collate_independent_robocasa(items: list[dict]) -> dict:
    return {
        "observation_tokens": torch.stack([x["observation_tokens"] for x in items]),
        "instruction_tokens": torch.stack([x["instruction_tokens"] for x in items]),
        "current_scene": stack_graphs([x["current_scene"] for x in items]),
        "target_scene": stack_graphs([x["target_scene"] for x in items]),
        "target_scene_h2": stack_graphs([x["target_scene_h2"] for x in items]),
        "target_scene_h4": stack_graphs([x["target_scene_h4"] for x in items]),
        "current_task": stack_graphs([x["current_task"] for x in items]),
        "target_task": stack_graphs([x["target_task"] for x in items]),
        "target_task_h2": stack_graphs([x["target_task_h2"] for x in items]),
        "target_task_h4": stack_graphs([x["target_task_h4"] for x in items]),
        "grounding": torch.stack([x["grounding"] for x in items]),
        "target_grounding": torch.stack([x["target_grounding"] for x in items]),
        "target_grounding_h2": torch.stack([x["target_grounding_h2"] for x in items]),
        "target_grounding_h4": torch.stack([x["target_grounding_h4"] for x in items]),
        "episode": torch.tensor([x["episode"] for x in items]),
        "frame": torch.tensor([x["frame"] for x in items]),
        "target_frame": torch.tensor([x["target_frame"] for x in items]),
    }
