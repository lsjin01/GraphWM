"""Shared episode loading, padding, and split logic for graph policies."""
import json
from pathlib import Path

import numpy as np
import torch

from robocasa_graph.settings import (
    ACTION_DIR, FEATURE_DIR, LABEL_DIR, STEP_LABEL_DIR,
    LEGACY_UNSEEN_TASKS, OFFICIAL_COMPOSITE_SEEN_TASKS,
    OFFICIAL_COMPOSITE_UNSEEN_TASKS,
)

MAX_STEPS = 24
FUTURE_HORIZON = 4       # 4 Hz feature steps = 1 second
ACTION_HORIZON = 20      # 20 Hz action steps = 1 second
IMAGE_DIM = 3 * 384
NEAR_CLASSES = 13
DEVICE = "cuda"

STAGES = json.loads((LABEL_DIR / "stage_vocab.json").read_text())
ALL_TASKS = tuple(sorted(path.name for path in FEATURE_DIR.iterdir() if path.is_dir()))
SEEN_TASKS = tuple(task for task in OFFICIAL_COMPOSITE_SEEN_TASKS if task in ALL_TASKS)
UNSEEN_TASKS = tuple(task for task in OFFICIAL_COMPOSITE_UNSEEN_TASKS if task in ALL_TASKS)
STEP_EMBEDDINGS = {
    task: np.load(STEP_LABEL_DIR / task / "step_emb.npy") for task in ALL_TASKS
}


def available_episodes(task: str, limit: int = 100) -> list[int]:
    roots = (FEATURE_DIR, LABEL_DIR, STEP_LABEL_DIR, ACTION_DIR)
    return [
        episode for episode in range(limit)
        if all((root / task / f"episode_{episode:06d}.npz").exists() for root in roots)
    ]


def load_episode(task: str, episode: int) -> dict[str, np.ndarray]:
    name = f"episode_{episode:06d}.npz"
    features = np.load(FEATURE_DIR / task / name)
    graph = np.load(LABEL_DIR / task / name)
    steps = np.load(STEP_LABEL_DIR / task / name)
    actions = np.load(ACTION_DIR / task / name)["action"]
    indices = features["idx"]
    indices = indices[indices < len(graph["stage"])]
    length = len(indices)
    image = features["feat"][:length].reshape(length, -1).astype(np.float32)
    inputs = np.concatenate([image, graph["proprio"][indices]], axis=1).astype(np.float32)
    chunks = np.zeros((length, ACTION_HORIZON, actions.shape[1]), np.float32)
    chunk_mask = np.zeros((length, ACTION_HORIZON), bool)
    for i, frame in enumerate(indices):
        segment = actions[frame:frame + ACTION_HORIZON]
        chunks[i, :len(segment)] = segment
        chunk_mask[i, :len(segment)] = True
    return {
        "x": inputs,
        "img": image,
        "step": steps["step"][indices],
        "hold": graph["holding"][indices].astype(np.float32),
        "mov": graph["moving"][indices].astype(np.float32),
        "near": graph["near"][indices],
        "chunks": chunks,
        "chunk_mask": chunk_mask,
    }


class EpisodeDataset(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        task, episode = self.items[index]
        item = load_episode(task, episode)
        item["emb"] = STEP_EMBEDDINGS[task]
        return item


def collate_episodes(batch):
    max_length = max(len(item["x"]) for item in batch)
    batch_size = len(batch)
    action_dim = batch[0]["chunks"].shape[2]
    out = {
        "x": torch.zeros(batch_size, max_length, IMAGE_DIM + 16),
        "img": torch.zeros(batch_size, max_length, IMAGE_DIM),
        "step": torch.full((batch_size, max_length), -100, dtype=torch.long),
        "hold": torch.zeros(batch_size, max_length),
        "mov": torch.zeros(batch_size, max_length),
        "near": torch.full((batch_size, max_length), -100, dtype=torch.long),
        "chunks": torch.zeros(batch_size, max_length, ACTION_HORIZON, action_dim),
        "chunk_mask": torch.zeros(batch_size, max_length, ACTION_HORIZON,
                                  dtype=torch.bool),
        "mask": torch.zeros(batch_size, max_length, dtype=torch.bool),
        "emb": torch.zeros(batch_size, MAX_STEPS, 384),
        "emb_mask": torch.zeros(batch_size, MAX_STEPS, dtype=torch.bool),
    }
    for i, item in enumerate(batch):
        length = len(item["x"])
        for key in ("x", "img", "step", "hold", "mov", "near", "chunks",
                    "chunk_mask"):
            out[key][i, :length] = torch.from_numpy(item[key])
        out["mask"][i, :length] = True
        step_count = min(len(item["emb"]), MAX_STEPS)
        out["emb"][i, :step_count] = torch.from_numpy(item["emb"][:step_count])
        out["emb_mask"][i, :step_count] = True
    return out


def experiment_splits(protocol: str = "official"):
    if protocol == "official":
        seen_tasks, unseen_tasks = SEEN_TASKS, UNSEEN_TASKS
    elif protocol == "legacy6":
        unseen_tasks = tuple(task for task in LEGACY_UNSEEN_TASKS if task in ALL_TASKS)
        seen_tasks = tuple(task for task in ALL_TASKS if task not in unseen_tasks)
    else:
        raise ValueError(f"unknown split protocol: {protocol}")
    train, validation, seen_test = [], [], []
    for task in seen_tasks:
        episodes = available_episodes(task)
        train.extend((task, episode) for episode in episodes[:85])
        validation.extend((task, episode) for episode in episodes[85:93])
        seen_test.extend((task, episode) for episode in episodes[93:])
    unseen = [
        (task, episode) for task in unseen_tasks for episode in available_episodes(task)
    ]
    return train, validation, seen_test, unseen