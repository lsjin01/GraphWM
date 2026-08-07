#!/usr/bin/env python3
"""Train/evaluate the PrepareCoffee instruction-conditioned graph waypoint model."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from graph_world_model.data.goal_waypoint import (  # noqa: E402
    PrepareCoffeeGoalWaypointDataset, collate_goal_waypoints,
)
from graph_world_model.goal_world_model import InstructionGoalGraphWorldModel  # noqa: E402
from graph_world_model.losses import graph_world_model_loss  # noqa: E402


def evaluate(model, loader, device, max_batches=None):
    totals = {"loss": 0.0, "node_mae": 0.0, "edge_tp": 0, "edge_fp": 0,
              "edge_fn": 0, "change_tp": 0, "change_fp": 0, "change_fn": 0, "n": 0}
    model.eval()
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            current, goal = batch["current"].to(device), batch["goal"].to(device)
            output = model(current, batch["active_task"].to(device))
            loss = graph_world_model_loss(output, current, goal)
            pred_nodes = current.node_features + output.node_delta
            valid = current.node_mask.unsqueeze(-1)
            node_mae = ((pred_nodes - goal.node_features).abs() * valid).sum() / valid.expand_as(pred_nodes).sum().clamp_min(1)
            pred_edge = output.edge_logits.sigmoid() >= 0.5
            pair = current.node_mask[:, :, None] & current.node_mask[:, None, :]
            totals["edge_tp"] += int((pred_edge & goal.adjacency & pair).sum())
            totals["edge_fp"] += int((pred_edge & ~goal.adjacency & pair).sum())
            totals["edge_fn"] += int((~pred_edge & goal.adjacency & pair).sum())
            pred_change = pred_edge != current.adjacency
            true_change = goal.adjacency != current.adjacency
            totals["change_tp"] += int((pred_change & true_change & pair).sum())
            totals["change_fp"] += int((pred_change & ~true_change & pair).sum())
            totals["change_fn"] += int((~pred_change & true_change & pair).sum())
            totals["loss"] += float(loss.total)
            totals["node_mae"] += float(node_mae)
            totals["n"] += 1
    p = totals["edge_tp"] / max(totals["edge_tp"] + totals["edge_fp"], 1)
    r = totals["edge_tp"] / max(totals["edge_tp"] + totals["edge_fn"], 1)
    cp = totals["change_tp"] / max(totals["change_tp"] + totals["change_fp"], 1)
    cr = totals["change_tp"] / max(totals["change_tp"] + totals["change_fn"], 1)
    return {
        "loss": totals["loss"] / max(totals["n"], 1),
        "node_mae": totals["node_mae"] / max(totals["n"], 1),
        "edge_f1": 2 * p * r / max(p + r, 1e-12),
        "edge_change_f1": 2 * cp * cr / max(cp + cr, 1e-12),
        "batches": totals["n"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, default=ROOT / "outputs/diffusion_graph_cache/PrepareCoffee")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/goal_world_model/PrepareCoffee")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-eval-batches", type=int)
    args = parser.parse_args()
    distributed = int(__import__("os").environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        dist.init_process_group("nccl")
        rank, local_rank = dist.get_rank(), int(__import__("os").environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank); device = torch.device("cuda", local_rank)
    else:
        rank = 0
        device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    random.seed(args.seed + rank); np.random.seed(args.seed + rank); torch.manual_seed(args.seed + rank)
    train = PrepareCoffeeGoalWaypointDataset(args.cache_root, "train")
    val = PrepareCoffeeGoalWaypointDataset(args.cache_root, "val")
    test = PrepareCoffeeGoalWaypointDataset(args.cache_root, "test")
    loader_args = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                       collate_fn=collate_goal_waypoints, pin_memory=device.type == "cuda")
    train_sampler = DistributedSampler(train, shuffle=True, seed=args.seed) if distributed else None
    train_loader = DataLoader(train, shuffle=train_sampler is None, sampler=train_sampler, **loader_args)
    val_loader = DataLoader(val, shuffle=False, **loader_args)
    model = InstructionGoalGraphWorldModel(hidden_dim=args.hidden_dim).to(device)
    raw_model = model
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history, best = [], float("inf")
    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train(); running = steps = 0
        for batch_index, batch in enumerate(train_loader):
            if args.max_train_batches is not None and batch_index >= args.max_train_batches:
                break
            current, goal = batch["current"].to(device), batch["goal"].to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(current, batch["active_task"].to(device))
            loss = graph_world_model_loss(output, current, goal)
            loss.total.backward(); optimizer.step()
            running += float(loss.total.detach()); steps += 1
        metrics = evaluate(model, val_loader, device, args.max_eval_batches) if rank == 0 else None
        if distributed:
            dist.barrier()
        if rank != 0:
            continue
        row = {"epoch": epoch + 1, "train_loss": running / max(steps, 1), **{f"val_{k}": v for k, v in metrics.items()}}
        history.append(row); print(json.dumps(row), flush=True)
        if metrics["loss"] < best:
            best = metrics["loss"]
            torch.save({"model": raw_model.state_dict(), "args": vars(args), "epoch": epoch + 1}, args.output_dir / "best.pt")
    if distributed:
        dist.barrier()
    if rank != 0:
        dist.destroy_process_group()
        return
    checkpoint = torch.load(args.output_dir / "best.pt", map_location=device, weights_only=False)
    raw_model.load_state_dict(checkpoint["model"])
    test_metrics = evaluate(raw_model, DataLoader(test, shuffle=False, **loader_args), device, args.max_eval_batches)
    summary = {
        "task": "PrepareCoffee", "target": "next_subtask_completion_graph",
        "train_samples": len(train), "val_samples": len(val), "test_samples": len(test),
        "parameters": sum(p.numel() for p in raw_model.parameters()),
        "best_epoch": checkpoint["epoch"], "test": test_metrics, "history": history,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary["test"], indent=2))
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
