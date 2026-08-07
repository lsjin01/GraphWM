from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from graph_world_model.cache import create_graph_cache
from graph_world_model.data.robocasa import (
    CachedRoboCasaGraphTransitionDataset,
    RoboCasaGraphTransitionDataset,
    collate_transitions,
)
from graph_world_model.losses import graph_world_model_loss
from graph_world_model.model import GraphWorldModel
from graph_world_model.paths import cache_root, require_path, robocasa_data_root


def validate(data_root: Path) -> int:
    required = ("features_v2", "gt_labels_v2", "actions_v2", "step_labels")
    missing = [str(data_root / name) for name in required if not (data_root / name).is_dir()]
    if missing:
        print("Missing RoboCasa365 inputs:\n- " + "\n- ".join(missing))
        return 1
    dataset = RoboCasaGraphTransitionDataset(data_root, max_episodes=1)
    sample = dataset[0]
    print(f"RoboCasa365 root: {data_root}")
    print(f"Transitions: {len(dataset):,}")
    print(f"Graph: {tuple(sample['current'].node_features.shape)}")
    print(f"Action: {tuple(sample['action'].shape)}")
    return 0


def smoke_train(
    data_root: Path,
    steps: int,
    device: str,
    cache_root: Path | None,
    output_path: Path | None,
) -> int:
    dataset = (
        CachedRoboCasaGraphTransitionDataset(cache_root)
        if cache_root
        else RoboCasaGraphTransitionDataset(data_root, max_episodes=1)
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=8, shuffle=True, collate_fn=collate_transitions
    )
    model = GraphWorldModel(context_topk=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    step = 0
    while step < steps:
        for batch in loader:
            current = batch["current"].to(device)
            future = batch["future"].to(device)
            action = batch["action"].to(device)
            output = model(current, action)
            losses = graph_world_model_loss(output, current, future)
            optimizer.zero_grad()
            losses.total.backward()
            optimizer.step()
            if step < 5 or (step + 1) % 20 == 0 or step + 1 == steps:
                print(
                    f"step={step} total={losses.total.item():.4f} "
                    f"node={losses.node_delta.item():.4f} edge={losses.edge.item():.4f} "
                    f"affected={losses.affected.item():.4f}"
                )
            step += 1
            if step >= steps:
                break
    model.eval()
    totals = {"affected_hits": 0, "affected_count": 0, "node_abs": 0.0, "node_count": 0}
    with torch.no_grad():
        for batch in loader:
            current = batch["current"].to(device)
            future = batch["future"].to(device)
            action = batch["action"].to(device)
            output = model(current, action)
            target_delta = future.node_features - current.node_features
            edge_changed = future.adjacency != current.adjacency
            affected = (
                (target_delta.abs().amax(-1) > 1e-4)
                | edge_changed.any(-1)
                | edge_changed.any(-2)
            )
            selected = torch.zeros_like(affected)
            selected.scatter_(1, output.selected_indices, True)
            totals["affected_hits"] += int((selected & affected).sum())
            totals["affected_count"] += int(affected.sum())
            totals["node_abs"] += float((output.node_delta - target_delta).abs().sum())
            totals["node_count"] += target_delta.numel()
    metrics = {
        "steps": steps,
        "transitions": len(dataset),
        "affected_recall_at_3": totals["affected_hits"] / max(1, totals["affected_count"]),
        "node_mae": totals["node_abs"] / max(1, totals["node_count"]),
    }
    print("metrics=" + json.dumps(metrics, sort_keys=True))
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"format_version": 1, "model": model.state_dict(), "metrics": metrics},
            output_path,
        )
        output_path.with_suffix(".json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(f"checkpoint={output_path.resolve()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="graph-world-model")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=robocasa_data_root(),
        help="RoboCasa365 root (default: ROBOCASA_DATA_ROOT)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate")
    cache = commands.add_parser("build-cache")
    cache.add_argument("--output", type=Path, default=cache_root())
    cache.add_argument("--task", action="append", dest="tasks")
    cache.add_argument("--max-episodes", type=int)
    cache.add_argument("--overwrite", action="store_true")
    smoke = commands.add_parser("smoke-train")
    smoke.add_argument("--steps", type=int, default=3)
    smoke.add_argument("--device", default="cpu")
    smoke.add_argument("--cache-root", type=Path)
    smoke.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command in {"validate", "build-cache"} or (
        args.command == "smoke-train" and args.cache_root is None
    ):
        args.data_root = require_path(
            args.data_root,
            variable="ROBOCASA_DATA_ROOT",
            purpose="RoboCasa365 data root",
        )
    if args.command == "validate":
        return validate(args.data_root)
    if args.command == "build-cache":
        outputs = create_graph_cache(
            args.data_root,
            args.output,
            tasks=args.tasks,
            max_episodes=args.max_episodes,
            overwrite=args.overwrite,
        )
        print(f"Graph cache episodes: {len(outputs)}")
        print(f"Cache root: {args.output.resolve()}")
        return 0
    return smoke_train(args.data_root, args.steps, args.device, args.cache_root, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
