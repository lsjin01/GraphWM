"""Dataset for instruction-conditioned subtask-completion graph waypoints."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from graph_world_model.types import GraphBatch, stack_graphs


def subtask_goal_indices(active_task: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the first frame after each active-task segment and a validity mask."""
    active_task = np.asarray(active_task)
    n = len(active_task)
    goals = np.arange(n, dtype=np.int64)
    valid = active_task >= 0
    start = 0
    while start < n:
        end = start + 1
        while end < n and active_task[end] == active_task[start]:
            end += 1
        # The first frame of the next segment contains the achieved boundary state.
        goal = min(end, n - 1)
        goals[start:end] = goal
        if end >= n or active_task[start] < 0:
            valid[start:end] = False
        start = end
    return goals, valid


class PrepareCoffeeGoalWaypointDataset(Dataset):
    def __init__(self, root: str | Path, split: str = "train", cache_episodes: int = 8):
        self.root = Path(root)
        self.cache_episodes = cache_episodes
        self._cache: OrderedDict[Path, dict[str, np.ndarray]] = OrderedDict()
        all_paths = sorted(self.root.glob("episode_*.npz"))
        split_mod = {"train": set(range(8)), "val": {8}, "test": {9}}[split]
        self.paths = [p for p in all_paths if int(p.stem.rsplit("_", 1)[1]) % 10 in split_mod]
        self.samples: list[tuple[int, int, int]] = []
        for episode_index, path in enumerate(self.paths):
            with np.load(path) as data:
                goals, valid = subtask_goal_indices(data["active_task"])
            self.samples.extend(
                (episode_index, frame, int(goals[frame]))
                for frame in np.flatnonzero(valid)
            )
        if not self.samples:
            raise FileNotFoundError(f"no valid {split} waypoint samples under {self.root}")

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

    @staticmethod
    def _graph(data: dict[str, np.ndarray], frame: int) -> GraphBatch:
        nodes = torch.from_numpy(data["scene_nodes"][frame]).float().unsqueeze(0)
        adjacency = torch.from_numpy(data["scene_adj"][frame]).bool().unsqueeze(0)
        n = nodes.shape[1]
        edge_features = torch.zeros(1, n, n, 6)
        edge_features[..., 0] = adjacency.float()
        node_types = nodes[..., :5].argmax(-1).long()
        return GraphBatch(nodes, edge_features, adjacency, node_types, torch.ones(1, n, dtype=torch.bool))

    def __getitem__(self, index: int) -> dict:
        episode_index, frame, goal = self.samples[index]
        data = self._episode(self.paths[episode_index])
        return {
            "current": self._graph(data, frame),
            "goal": self._graph(data, goal),
            "active_task": torch.tensor(int(data["active_task"][frame])),
            "episode": int(self.paths[episode_index].stem.rsplit("_", 1)[1]),
            "frame": frame,
            "goal_frame": goal,
        }


def collate_goal_waypoints(items: list[dict]) -> dict:
    return {
        "current": stack_graphs([x["current"] for x in items]),
        "goal": stack_graphs([x["goal"] for x in items]),
        "active_task": torch.stack([x["active_task"] for x in items]),
        "episode": torch.tensor([x["episode"] for x in items]),
        "frame": torch.tensor([x["frame"] for x in items]),
        "goal_frame": torch.tensor([x["goal_frame"] for x in items]),
    }
