from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from graph_world_model.types import GraphBatch, stack_graphs


NODE_ROBOT, NODE_OBJECT, NODE_FIXTURE, NODE_TASK = range(4)
EDGE_NEAR, EDGE_HOLDING, EDGE_GROUND_OBJECT, EDGE_GROUND_FIXTURE, EDGE_ACTOR, EDGE_SELF = range(6)


def graph_from_labels(
    labels: dict[str, np.ndarray], frame: int, step: int, node_dim: int = 32
) -> GraphBatch:
    """Build the baseline persistent-slot graph for one RoboCasa frame."""
    nodes = torch.zeros(1, 4, node_dim)
    proprio = torch.from_numpy(labels["proprio"][frame]).float()
    nodes[0, NODE_ROBOT, : min(node_dim, len(proprio))] = proprio[:node_dim]
    nodes[0, NODE_OBJECT, 0] = float(labels["holding"][frame])
    nodes[0, NODE_OBJECT, 1] = float(labels["moving"][frame])
    nodes[0, NODE_FIXTURE, 0] = int(labels["near"][frame]) / 12.0
    nodes[0, NODE_TASK, 0] = float(labels["stage"][frame]) / 16.0
    nodes[0, NODE_TASK, 1] = float(step) / 24.0
    adjacency = torch.eye(4, dtype=torch.bool).unsqueeze(0)
    edges = torch.zeros(1, 4, 4, 6)
    edges[0, torch.arange(4), torch.arange(4), EDGE_SELF] = 1
    relation_pairs = [
        (NODE_ROBOT, NODE_FIXTURE, EDGE_NEAR),
        (NODE_TASK, NODE_OBJECT, EDGE_GROUND_OBJECT),
        (NODE_TASK, NODE_FIXTURE, EDGE_GROUND_FIXTURE),
        (NODE_TASK, NODE_ROBOT, EDGE_ACTOR),
    ]
    if labels["holding"][frame] > 0.5:
        relation_pairs.append((NODE_ROBOT, NODE_OBJECT, EDGE_HOLDING))
    for source, target, relation in relation_pairs:
        adjacency[0, source, target] = adjacency[0, target, source] = True
        edges[0, source, target, relation] = edges[0, target, source, relation] = 1
    return GraphBatch(
        node_features=nodes,
        edge_features=edges,
        adjacency=adjacency,
        node_types=torch.tensor([[NODE_ROBOT, NODE_OBJECT, NODE_FIXTURE, NODE_TASK]]),
        node_mask=torch.ones(1, 4, dtype=torch.bool),
    )


def build_episode_cache(
    task: str,
    feature_path: Path,
    label_path: Path,
    action_path: Path,
    node_dim: int = 32,
) -> dict:
    """Materialize feature-rate graphs and interval actions for one episode."""
    with np.load(feature_path) as features, np.load(label_path) as labels_np, np.load(
        action_path
    ) as actions_np:
        indices = features["idx"].astype(np.int64)
        labels = {key: labels_np[key] for key in labels_np.files}
        raw_actions = actions_np["action"]
        graphs = [
            graph_from_labels(labels, int(frame), step, node_dim)
            for step, frame in enumerate(indices)
        ]
        interval_actions = [
            torch.from_numpy(raw_actions[int(start):int(end)].mean(0).astype(np.float32))
            for start, end in zip(indices[:-1], indices[1:])
        ]
    return {
        "format_version": 1,
        "task": task,
        "episode": int(feature_path.stem.split("_")[-1]),
        "frame_indices": torch.from_numpy(indices),
        "node_features": torch.cat([graph.node_features for graph in graphs]),
        "edge_features": torch.cat([graph.edge_features for graph in graphs]),
        "adjacency": torch.cat([graph.adjacency for graph in graphs]),
        "node_types": torch.cat([graph.node_types for graph in graphs]),
        "node_mask": torch.cat([graph.node_mask for graph in graphs]),
        "actions": torch.stack(interval_actions),
    }


class RoboCasaGraphTransitionDataset(Dataset):
    """Adapt RoboCasa365 v2 arrays to scene-task graph transitions.

    Persistent nodes are robot, manipulated-object slot, current fixture slot,
    and current task slot. This is an executable baseline schema; object-level
    MuJoCo extraction can replace the adapter without changing the model API.
    """

    def __init__(
        self,
        root: str | Path,
        tasks: list[str] | None = None,
        max_episodes: int | None = None,
        node_dim: int = 32,
    ) -> None:
        self.root = Path(root)
        self.node_dim = node_dim
        self.feature_root = self.root / "features_v2"
        self.label_root = self.root / "gt_labels_v2"
        self.action_root = self.root / "actions_v2"
        available_tasks = sorted(path.name for path in self.feature_root.iterdir() if path.is_dir())
        selected_tasks = tasks or available_tasks
        self.episodes: list[tuple[str, Path, Path, Path]] = []
        self.index: list[tuple[int, int]] = []
        for task in selected_tasks:
            feature_files = sorted((self.feature_root / task).glob("episode_*.npz"))
            if max_episodes is not None:
                feature_files = feature_files[:max_episodes]
            for feature_path in feature_files:
                label_path = self.label_root / task / feature_path.name
                action_path = self.action_root / task / feature_path.name
                if not (label_path.exists() and action_path.exists()):
                    continue
                episode_index = len(self.episodes)
                self.episodes.append((task, feature_path, label_path, action_path))
                with np.load(feature_path) as features:
                    length = max(0, len(features["idx"]) - 1)
                self.index.extend((episode_index, step) for step in range(length))
        if not self.index:
            raise FileNotFoundError(f"no aligned RoboCasa365 episodes found under {self.root}")

    def __len__(self) -> int:
        return len(self.index)

    def _graph(self, labels: dict[str, np.ndarray], frame: int, step: int) -> GraphBatch:
        return graph_from_labels(labels, frame, step, self.node_dim)

    def __getitem__(self, item: int) -> dict:
        episode, step = self.index[item]
        task, feature_path, label_path, action_path = self.episodes[episode]
        with np.load(feature_path) as features, np.load(label_path) as labels_np, np.load(
            action_path
        ) as actions_np:
            indices = features["idx"]
            frame, next_frame = int(indices[step]), int(indices[step + 1])
            labels = {key: labels_np[key] for key in labels_np.files}
            actions = actions_np["action"]
            action = actions[frame:next_frame].mean(0).astype(np.float32)
            current = self._graph(labels, frame, step)
            future = self._graph(labels, next_frame, step + 1)
        return {"current": current, "future": future, "action": torch.from_numpy(action), "task": task}


def collate_transitions(items: list[dict]) -> dict:
    return {
        "current": stack_graphs([item["current"] for item in items]),
        "future": stack_graphs([item["future"] for item in items]),
        "action": torch.stack([item["action"] for item in items]),
        "task": [item["task"] for item in items],
    }


class CachedRoboCasaGraphTransitionDataset(Dataset):
    """Read episode tensor caches without reopening source NPZ files per sample."""

    def __init__(self, cache_root: str | Path, tasks: list[str] | None = None) -> None:
        self.cache_root = Path(cache_root)
        task_dirs = (
            [self.cache_root / task for task in tasks]
            if tasks
            else sorted(path for path in self.cache_root.iterdir() if path.is_dir())
        )
        self.files = [path for directory in task_dirs for path in sorted(directory.glob("episode_*.pt"))]
        self.episodes, self.index = [], []
        for path in self.files:
            episode = torch.load(path, map_location="cpu", weights_only=True)
            if episode.get("format_version") != 1:
                raise ValueError(f"unsupported cache format in {path}")
            episode_index = len(self.episodes)
            self.episodes.append(episode)
            self.index.extend((episode_index, step) for step in range(len(episode["actions"])))
        if not self.index:
            raise FileNotFoundError(f"no graph cache files found under {self.cache_root}")

    def __len__(self) -> int:
        return len(self.index)

    @staticmethod
    def _at(episode: dict, step: int) -> GraphBatch:
        return GraphBatch(
            node_features=episode["node_features"][step:step + 1],
            edge_features=episode["edge_features"][step:step + 1],
            adjacency=episode["adjacency"][step:step + 1],
            node_types=episode["node_types"][step:step + 1],
            node_mask=episode["node_mask"][step:step + 1],
        )

    def __getitem__(self, item: int) -> dict:
        episode_index, step = self.index[item]
        episode = self.episodes[episode_index]
        return {
            "current": self._at(episode, step),
            "future": self._at(episode, step + 1),
            "action": episode["actions"][step],
            "task": episode["task"],
        }
