#!/usr/bin/env python3
"""Evaluate the goal-graph world model against a copy-current baseline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from graph_world_model.data.goal_waypoint import (  # noqa: E402
    PrepareCoffeeGoalWaypointDataset,
    collate_goal_waypoints,
)
from graph_world_model.goal_world_model import InstructionGoalGraphWorldModel  # noqa: E402


def binary_counts(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> tuple[int, int, int]:
    return (
        int((pred & target & mask).sum()),
        int((pred & ~target & mask).sum()),
        int((~pred & target & mask).sum()),
    )


def f_scores(counts: list[int]) -> dict[str, float]:
    tp, fp, fn = counts
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_args = checkpoint.get("args", {})
    model = InstructionGoalGraphWorldModel(hidden_dim=int(model_args.get("hidden_dim", 192)))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()

    dataset = PrepareCoffeeGoalWaypointDataset(args.cache_root, "test")
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        collate_fn=collate_goal_waypoints, pin_memory=device.type == "cuda",
    )
    totals = {
        "model_edge": [0, 0, 0], "model_change": [0, 0, 0],
        "copy_edge": [0, 0, 0], "copy_change": [0, 0, 0],
        "model_node_abs": 0.0, "copy_node_abs": 0.0, "node_values": 0,
        "model_exact": 0, "copy_exact": 0, "samples": 0,
    }
    with torch.inference_mode():
        for batch in loader:
            current, goal = batch["current"].to(device), batch["goal"].to(device)
            output = model(current, batch["active_task"].to(device))
            model_edge = output.edge_logits.sigmoid() >= 0.5
            copy_edge = current.adjacency
            pair = current.node_mask[:, :, None] & current.node_mask[:, None, :]
            true_change = goal.adjacency != current.adjacency
            model_change = model_edge != current.adjacency
            copy_change = torch.zeros_like(true_change)
            for key, pred, target in (
                ("model_edge", model_edge, goal.adjacency),
                ("copy_edge", copy_edge, goal.adjacency),
                ("model_change", model_change, true_change),
                ("copy_change", copy_change, true_change),
            ):
                counts = binary_counts(pred, target, pair)
                totals[key] = [a + b for a, b in zip(totals[key], counts)]
            valid = current.node_mask.unsqueeze(-1).expand_as(current.node_features)
            model_nodes = current.node_features + output.node_delta
            totals["model_node_abs"] += float(((model_nodes - goal.node_features).abs() * valid).sum())
            totals["copy_node_abs"] += float(((current.node_features - goal.node_features).abs() * valid).sum())
            totals["node_values"] += int(valid.sum())
            model_wrong = ((model_edge != goal.adjacency) & pair).flatten(1).any(1)
            copy_wrong = ((copy_edge != goal.adjacency) & pair).flatten(1).any(1)
            totals["model_exact"] += int((~model_wrong).sum())
            totals["copy_exact"] += int((~copy_wrong).sum())
            totals["samples"] += current.node_features.shape[0]

    result = {
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "parameters": sum(p.numel() for p in model.parameters()),
        "test_episodes": len(dataset.paths),
        "test_samples": totals["samples"],
        "model": {
            "node_mae": totals["model_node_abs"] / totals["node_values"],
            "edge": f_scores(totals["model_edge"]),
            "edge_change": f_scores(totals["model_change"]),
            "exact_edge_graph_rate": totals["model_exact"] / totals["samples"],
        },
        "copy_current_baseline": {
            "node_mae": totals["copy_node_abs"] / totals["node_values"],
            "edge": f_scores(totals["copy_edge"]),
            "edge_change": f_scores(totals["copy_change"]),
            "exact_edge_graph_rate": totals["copy_exact"] / totals["samples"],
        },
    }
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
