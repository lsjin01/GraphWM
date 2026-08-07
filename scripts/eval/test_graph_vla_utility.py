#!/usr/bin/env python3
"""Controlled oracle test of whether scene-task graph state helps action prediction.

All conditions use exactly the same policy and parameter count:
  rgb:      RGB + proprio + an all-zero graph vector
  shuffled: RGB + proprio + a graph vector randomly drawn from another sample
  aligned:  RGB + proprio + the temporally aligned GT graph vector

This is an offline VLA-style action-chunk prediction test, not closed-loop policy
evaluation. GT graph actions are never used as inputs.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


TASKS = [
    "task/primitive/acquire_mug",
    "task/primitive/transport_mug",
    "task/primitive/align_release_mug",
    "task/primitive/press_button",
]
PREDICATES = ["success", "mug_under_dispenser", "machine_on", "gripper_button_far"]
EDGES = [
    ("entity/robot", "entity/mug", "holds"),
    ("fixture/cabinet", "entity/mug", "temporally_contains"),
    ("fixture/coffee_machine", "entity/mug", "temporally_contains"),
    ("part/coffee_machine/dispenser", "entity/mug", "aligned_under"),
    ("fixture/cabinet", "entity/distractor", "temporally_contains"),
]
GRAPH_DIM = 5 + len(PREDICATES) + len(EDGES) + 7 + 7 + 3 + 3


def graph_vector(frame: dict) -> np.ndarray:
    """Fixed-order, action-free vectorization of the hierarchical GT graph."""
    task = np.zeros(5, np.float32)
    active = frame["active_task"]
    task[TASKS.index(active) if active in TASKS else 4] = 1
    predicates = np.asarray(
        [float(frame["predicates"].get(key, False)) for key in PREDICATES],
        dtype=np.float32,
    )
    present = {tuple(edge) for edge in frame["dynamic_edges"]}
    edges = np.asarray([float(edge in present) for edge in EDGES], dtype=np.float32)
    states = frame["node_state"]
    mug = states["entity/mug"]
    distractor = states["entity/distractor"]
    cabinet = states["fixture/cabinet"]
    machine = states["fixture/coffee_machine"]
    mug_pose = np.asarray(mug["position"] + mug["quaternion_wxyz"], np.float32)
    distractor_pose = np.asarray(
        distractor["position"] + distractor["quaternion_wxyz"], np.float32
    )
    mug_cabinet = np.asarray(mug["position"], np.float32) - np.asarray(
        cabinet["position"], np.float32
    )
    mug_machine = np.asarray(mug["position"], np.float32) - np.asarray(
        machine["position"], np.float32
    )
    vector = np.concatenate(
        [task, predicates, edges, mug_pose, distractor_pose, mug_cabinet, mug_machine]
    )
    assert vector.shape == (GRAPH_DIM,)
    return vector


def episode_layout(dataset: Path, episode: int) -> int:
    path = dataset / "extras" / f"episode_{episode:06d}" / "ep_meta.json"
    meta = json.loads(path.read_text())
    return int(meta["layout_id"])


def load_episode(
    root: Path, graph_root: Path, dataset: Path, episode: int, chunk: int,
    graph_offset: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    feature = np.load(
        root / "features_v2" / "PrepareCoffee" / f"episode_{episode:06d}.npz"
    )
    labels = np.load(
        root / "gt_labels_v2" / "PrepareCoffee" / f"episode_{episode:06d}.npz"
    )
    actions = np.load(
        root / "actions_v2" / "PrepareCoffee" / f"episode_{episode:06d}.npz"
    )["action"].astype(np.float32)
    graph_path = graph_root / f"episode_{episode:06d}.graph_gt.json.gz"
    with gzip.open(graph_path, "rt", encoding="utf-8") as handle:
        graph = json.load(handle)

    indices = feature["idx"]
    n = min(len(indices), len(feature["feat"]))
    indices = indices[:n]
    valid = (indices + chunk <= len(actions)) & (
        indices + graph_offset < len(graph["frames"])
    )
    indices = indices[valid]
    visual = feature["feat"][:n][valid].reshape(len(indices), -1).astype(np.float32)
    proprio = labels["proprio"][indices].astype(np.float32)
    observation = np.concatenate([visual, proprio], axis=1)
    graph_x = np.stack(
        [graph_vector(graph["frames"][int(i) + graph_offset]) for i in indices]
    )
    target = np.stack([actions[i : i + chunk].reshape(-1) for i in indices])
    return observation, graph_x, target, indices


class Policy(nn.Module):
    def __init__(self, obs_dim: int, graph_dim: int, out_dim: int, width: int):
        super().__init__()
        self.obs = nn.Sequential(nn.LayerNorm(obs_dim), nn.Linear(obs_dim, width), nn.GELU())
        self.graph = nn.Sequential(
            nn.LayerNorm(graph_dim), nn.Linear(graph_dim, width // 2), nn.GELU()
        )
        self.head = nn.Sequential(
            nn.Linear(width + width // 2, width),
            nn.GELU(),
            nn.Linear(width, out_dim),
        )

    def forward(self, obs: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.obs(obs), self.graph(graph)], dim=-1))


def metrics(pred: np.ndarray, target: np.ndarray, chunk: int) -> dict:
    error = np.abs(pred - target).reshape(-1, chunk, 12)
    groups = {
        "all": list(range(12)),
        "base": list(range(5)),
        "arm": list(range(5, 11)),
        "gripper": [11],
    }
    return {f"mae_{key}": float(error[:, :, dims].mean()) for key, dims in groups.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    data_root = Path(os.environ.get("ROBOCASA_DATA_ROOT", "/dataset/robocasa365"))
    parser.add_argument("--data-root", type=Path, default=data_root)
    parser.add_argument(
        "--graph-root", type=Path, default=Path("outputs/graph_gt/PrepareCoffee")
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=data_root
        / "raw_datasets/v1.0/target/composite/PrepareCoffee/20250812/lerobot",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/experiments/preparecoffee/graph_vla_utility.json"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--chunk", type=int, default=10)
    parser.add_argument(
        "--graph-offset", type=int, default=0,
        help="Oracle graph horizon relative to observation t (use 1 for G_{t+1}).",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--save-dir", type=Path)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    episodes = sorted(
        int(path.stem.split("_")[-1])
        for path in (args.data_root / "features_v2" / "PrepareCoffee").glob("episode_*.npz")
        if (args.graph_root / f"{path.stem}.graph_gt.json.gz").exists()
    )
    split_eps = {"train": [], "validation": [], "test": []}
    layout_sets = {"train": set(range(1, 8)), "validation": {8}, "test": {9, 10}}
    for episode in episodes:
        layout = episode_layout(args.dataset, episode)
        for split, layouts in layout_sets.items():
            if layout in layouts:
                split_eps[split].append(episode)
                break

    arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    sample_episode: dict[str, np.ndarray] = {}
    for split, eps in split_eps.items():
        loaded = [
            load_episode(
                args.data_root, args.graph_root, args.dataset, ep, args.chunk,
                args.graph_offset,
            )
            for ep in eps
        ]
        arrays[split] = tuple(np.concatenate([item[i] for item in loaded]) for i in range(4))
        sample_episode[split] = np.concatenate(
            [np.full(len(item[0]), ep, dtype=np.int32) for ep, item in zip(eps, loaded)]
        )

    obs_mean = arrays["train"][0].mean(0)
    obs_std = arrays["train"][0].std(0).clip(1e-5)
    graph_mean = arrays["train"][1].mean(0)
    graph_std = arrays["train"][1].std(0).clip(1e-5)
    action_mean = arrays["train"][2].mean(0)
    action_std = arrays["train"][2].std(0).clip(1e-4)

    normalized = {}
    for split, (obs, graph, action, _) in arrays.items():
        normalized[split] = (
            ((obs - obs_mean) / obs_std).astype(np.float32),
            ((graph - graph_mean) / graph_std).astype(np.float32),
            ((action - action_mean) / action_std).astype(np.float32),
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    predictions = {}
    for condition in ["rgb", "shuffled", "aligned"]:
        torch.manual_seed(args.seed)
        model = Policy(
            normalized["train"][0].shape[1], GRAPH_DIM, args.chunk * 12, args.width
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        train_obs, train_graph, train_action = normalized["train"]
        if condition == "rgb":
            condition_graph = np.zeros_like(train_graph)
        elif condition == "shuffled":
            condition_graph = train_graph[np.random.default_rng(args.seed).permutation(len(train_graph))]
        else:
            condition_graph = train_graph
        loader = DataLoader(
            TensorDataset(
                torch.from_numpy(train_obs),
                torch.from_numpy(condition_graph),
                torch.from_numpy(train_action),
            ),
            batch_size=args.batch_size,
            shuffle=True,
        )
        best_state, best_val = None, float("inf")
        for epoch in range(args.epochs):
            model.train()
            for obs, graph, action in loader:
                obs, graph, action = obs.to(device), graph.to(device), action.to(device)
                loss = nn.functional.smooth_l1_loss(model(obs, graph), action)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                val_obs, val_graph, val_action = normalized["validation"]
                if condition == "rgb":
                    val_graph = np.zeros_like(val_graph)
                elif condition == "shuffled":
                    val_graph = val_graph[np.random.default_rng(args.seed).permutation(len(val_graph))]
                val_pred = model(
                    torch.from_numpy(val_obs).to(device),
                    torch.from_numpy(val_graph).to(device),
                ).cpu().numpy()
                val_loss = float(np.mean(np.abs(val_pred - val_action)))
            if val_loss < best_val:
                best_val = val_loss
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.eval()
        test_obs, test_graph, test_action = normalized["test"]
        if condition == "rgb":
            test_graph = np.zeros_like(test_graph)
        elif condition == "shuffled":
            test_graph = test_graph[np.random.default_rng(args.seed + 1).permutation(len(test_graph))]
        with torch.no_grad():
            pred_norm = model(
                torch.from_numpy(test_obs).to(device),
                torch.from_numpy(test_graph).to(device),
            ).cpu().numpy()
        pred = pred_norm * action_std + action_mean
        target = arrays["test"][2]
        predictions[condition] = pred
        result = metrics(pred, target, args.chunk)
        result["normalized_mae"] = float(np.mean(np.abs(pred_norm - test_action)))
        result["best_validation_normalized_mae"] = best_val
        result["parameters"] = sum(parameter.numel() for parameter in model.parameters())
        results[condition] = result
        if args.save_dir is not None:
            args.save_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": best_state,
                    "condition": condition,
                    "obs_dim": normalized["train"][0].shape[1],
                    "graph_dim": GRAPH_DIM,
                    "chunk": args.chunk,
                    "width": args.width,
                    "obs_mean": obs_mean,
                    "obs_std": obs_std,
                    "graph_mean": graph_mean,
                    "graph_std": graph_std,
                    "action_mean": action_mean,
                    "action_std": action_std,
                },
                args.save_dir / f"{condition}.pt",
            )
        print(condition, json.dumps(result, sort_keys=True), flush=True)

    # Paired episode-level comparison, which avoids treating correlated frames as IID.
    episode_ids = sample_episode["test"]
    paired = {}
    for condition in ["shuffled", "aligned"]:
        deltas = []
        for episode in sorted(set(episode_ids.tolist())):
            mask = episode_ids == episode
            base = np.abs(predictions["rgb"][mask] - arrays["test"][2][mask]).mean()
            other = np.abs(predictions[condition][mask] - arrays["test"][2][mask]).mean()
            deltas.append(float((base - other) / max(base, 1e-8) * 100))
        rng = np.random.default_rng(args.seed)
        boot = np.asarray(
            [np.mean(rng.choice(deltas, len(deltas), replace=True)) for _ in range(10000)]
        )
        paired[condition] = {
            "mean_episode_improvement_percent": float(np.mean(deltas)),
            "episodes_improved": int(np.sum(np.asarray(deltas) > 0)),
            "episodes_total": len(deltas),
            "bootstrap_95ci_percent": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        }

    report = {
        "experiment": "GT graph utility for VLA-style action-chunk prediction",
        "claim_scope": "offline oracle upper-bound; not closed-loop success",
        "device": str(device),
        "feature": "3-camera DINOv2 (3x384) + proprio (16)",
        "instruction": "constant PrepareCoffee instruction (no discriminative variation)",
        "graph_dim": GRAPH_DIM,
        "graph_offset": args.graph_offset,
        "graph_input": f"oracle G_(t+{args.graph_offset})",
        "action_chunk": [args.chunk, 12],
        "layout_split": {key: sorted(value) for key, value in layout_sets.items()},
        "episode_counts": {key: len(value) for key, value in split_eps.items()},
        "sample_counts": {key: len(value[0]) for key, value in arrays.items()},
        "conditions": results,
        "paired_test": paired,
        "notes": [
            "Every condition has the same architecture and parameter count.",
            "The RGB condition receives zero graph input.",
            "The shuffled condition controls for extra graph-branch capacity.",
            "No action field from graph GT is used as model input.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
