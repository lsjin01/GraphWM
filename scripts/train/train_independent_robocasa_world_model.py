#!/usr/bin/env python3
"""DDP trainer for the independent RoboCasa scene-task graph world model."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Sampler

from graph_world_model.data.independent_robocasa import (
    IndependentRoboCasaDataset, collate_independent_robocasa,
)
from graph_world_model.independent_world_model import (
    IndependentObservationGraphWorldModel, IndependentWorldModelInput,
)
from graph_world_model.losses import scene_task_world_model_loss
from graph_world_model.types import GraphBatch


class EpisodeGroupedDistributedSampler(Sampler[int]):
    """Shuffle at episode and frame level without repeatedly inflating NPZ files.

    Each rank receives one contiguous part of an episode-grouped global order.
    Padding gives every DDP rank exactly the same number of optimizer steps.
    """

    def __init__(self, dataset, rank: int, world_size: int, shuffle: bool, seed: int):
        self.dataset = dataset
        self.rank = rank
        self.world_size = world_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.num_samples = (len(dataset) + world_size - 1) // world_size
        groups: dict[int, list[int]] = {}
        for sample_index, (episode_index, _, _) in enumerate(dataset.samples):
            groups.setdefault(episode_index, []).append(sample_index)
        self.groups = groups

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        episode_ids = list(self.groups)
        if self.shuffle:
            permutation = torch.randperm(len(episode_ids), generator=generator).tolist()
            episode_ids = [episode_ids[i] for i in permutation]
        ordered = []
        for episode_id in episode_ids:
            indices = self.groups[episode_id]
            if self.shuffle:
                permutation = torch.randperm(len(indices), generator=generator).tolist()
                indices = [indices[i] for i in permutation]
            ordered.extend(indices)
        total = self.num_samples * self.world_size
        if len(ordered) < total:
            ordered.extend(ordered[:total - len(ordered)])
        start = self.rank * self.num_samples
        return iter(ordered[start:start + self.num_samples])


def move_graph(graph, device):
    return graph.to(device)


def masked_graph(graph: GraphBatch, probability: float) -> GraphBatch:
    if probability <= 0:
        return graph
    masked = (torch.rand_like(graph.node_mask.float()) < probability) & graph.node_mask
    features = graph.node_features.masked_fill(masked.unsqueeze(-1), 0.0)
    return GraphBatch(features, graph.edge_features, graph.adjacency,
                      graph.node_types, graph.node_mask)


def make_inputs(batch, device, horizon_index=0, graph_mask_probability=0.0):
    scene_graph = move_graph(batch["current_scene"], device)
    task_graph = move_graph(batch["current_task"], device)
    scene_graph = masked_graph(scene_graph, graph_mask_probability)
    task_graph = masked_graph(task_graph, graph_mask_probability)
    batch_size = batch["observation_tokens"].shape[0]
    return IndependentWorldModelInput(
        observation_tokens=batch["observation_tokens"].to(device),
        instruction_tokens=batch["instruction_tokens"].to(device),
        scene_graph=scene_graph,
        task_graph=task_graph,
        task_scene_grounding=batch["grounding"].to(device),
        prediction_horizon=torch.full((batch_size,), horizon_index,
                                      dtype=torch.long, device=device),
    )


def binary_counts(logits, target, valid):
    prediction = logits.sigmoid() >= 0.5
    target = target.bool()
    return torch.stack((
        (prediction & target & valid).sum(),
        (prediction & ~target & valid).sum(),
        (~prediction & target & valid).sum(),
    )).double()


def graph_metric_sums(output, current, target):
    """Return additive metrics; off-diagonal edges avoid identity-edge inflation."""
    valid_nodes = current.node_mask & target.node_mask
    predicted_nodes = current.node_features + output.node_delta
    absolute_error = (predicted_nodes - target.node_features).abs()
    node_sum = (absolute_error * valid_nodes.unsqueeze(-1)).sum().double()
    node_count = (valid_nodes.sum() * target.node_features.shape[-1]).double()
    pairs = valid_nodes[:, :, None] & valid_nodes[:, None, :]
    diagonal = torch.eye(pairs.shape[-1], dtype=torch.bool, device=pairs.device).unsqueeze(0)
    edge_counts = binary_counts(output.edge_logits, target.adjacency, pairs & ~diagonal)
    return torch.cat((node_sum[None], node_count[None], edge_counts))


def f1_from_counts(tp, fp, fn):
    return float(2.0 * tp / max(2.0 * tp + fp + fn, 1.0))


def run_epoch(model, loader, device, optimizer=None, max_steps=None,
              graph_mask_probability=0.0, force_horizon=None):
    training = optimizer is not None; model.train(training)
    totals = {"loss": 0.0, "scene": 0.0, "task": 0.0, "grounding": 0.0, "steps": 0}
    metric_sums = torch.zeros(13, dtype=torch.double, device=device)
    context = torch.enable_grad if training else torch.inference_mode
    with context():
        for step, batch in enumerate(loader):
            if max_steps is not None and step >= max_steps: break
            horizon_index = (step % 3 if training else 0) if force_horizon is None else force_horizon
            suffix = ("", "_h2", "_h4")[horizon_index]
            inputs = make_inputs(batch, device, horizon_index,
                                 graph_mask_probability if training else 0.0)
            output = model(inputs)
            current_scene = move_graph(batch["current_scene"], device)
            current_task = move_graph(batch["current_task"], device)
            target_scene = move_graph(batch[f"target_scene{suffix}"], device)
            target_task = move_graph(batch[f"target_task{suffix}"], device)
            target_grounding = batch[f"target_grounding{suffix}"].to(device)
            loss = scene_task_world_model_loss(
                output, current_scene, target_scene,
                current_task, target_task, target_grounding,
            )
            if training:
                optimizer.zero_grad(set_to_none=True); loss.total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            totals["loss"] += float(loss.total.detach())
            totals["scene"] += float(loss.scene.total.detach())
            totals["task"] += float(loss.task.total.detach())
            totals["grounding"] += float(loss.grounding.detach()); totals["steps"] += 1
            with torch.no_grad():
                scene_stats = graph_metric_sums(output.scene, current_scene, target_scene)
                task_stats = graph_metric_sums(output.task, current_task, target_task)
                grounding_valid = current_scene.node_mask[:, :, None] & current_task.node_mask[:, None, :]
                grounding_stats = binary_counts(output.grounding_logits, target_grounding, grounding_valid)
                metric_sums += torch.cat((scene_stats, task_stats, grounding_stats))
    values = torch.tensor([totals[k] for k in ("loss", "scene", "task", "grounding", "steps")], device=device)
    if dist.is_initialized(): dist.all_reduce(values)
    if dist.is_initialized(): dist.all_reduce(metric_sums)
    steps = max(float(values[-1]), 1.0)
    result = {k: float(values[i] / steps) for i, k in enumerate(("loss", "scene", "task", "grounding"))}
    result.update({
        "scene_node_mae": float(metric_sums[0] / metric_sums[1].clamp_min(1)),
        "scene_edge_f1": f1_from_counts(*metric_sums[2:5].tolist()),
        "task_node_mae": float(metric_sums[5] / metric_sums[6].clamp_min(1)),
        "task_edge_f1": f1_from_counts(*metric_sums[7:10].tolist()),
        "grounding_f1": f1_from_counts(*metric_sums[10:13].tolist()),
    })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32, help="per-GPU batch")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--graph-mask-probability", type=float, default=0.0)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--message-passing-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-train-steps", type=int)
    parser.add_argument("--resume", action="store_true",
                        help="resume model/optimizer/scheduler/history from latest.pt")
    args = parser.parse_args()

    rank = int(os.environ.get("RANK", 0)); local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1: dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank); device = torch.device("cuda", local_rank)
    torch.manual_seed(args.seed + rank)
    train = IndependentRoboCasaDataset(args.cache_root, "train")
    val = IndependentRoboCasaDataset(args.cache_root, "val")
    test = IndependentRoboCasaDataset(args.cache_root, "test")
    probe = train[0]
    scene_node_dim = probe["current_scene"].node_features.shape[-1]
    task_node_dim = probe["current_task"].node_features.shape[-1]
    train_sampler = EpisodeGroupedDistributedSampler(train, rank, world_size, True, args.seed)
    val_sampler = EpisodeGroupedDistributedSampler(val, rank, world_size, False, args.seed)
    test_sampler = EpisodeGroupedDistributedSampler(test, rank, world_size, False, args.seed)
    loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.workers,
                         collate_fn=collate_independent_robocasa, pin_memory=True,
                         persistent_workers=args.workers > 0)
    train_loader = DataLoader(train, shuffle=False, sampler=train_sampler, **loader_kwargs)
    val_loader = DataLoader(val, shuffle=False, sampler=val_sampler, **loader_kwargs)
    test_loader = DataLoader(test, shuffle=False, sampler=test_sampler, **loader_kwargs)
    model = IndependentObservationGraphWorldModel(
        node_dim=scene_node_dim, observation_dim=512, instruction_dim=512,
        task_node_dim=task_node_dim,
        hidden_dim=args.hidden_dim, num_heads=args.heads, fusion_layers=args.layers,
        message_passing_steps=args.message_passing_steps,
    ).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    if world_size > 1: model = DistributedDataParallel(model, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history, best, start_epoch = [], float("inf"), 1
    latest_path = args.output_dir / "latest.pt"
    resume_payload = None
    if args.resume and latest_path.exists():
        payload = torch.load(latest_path, map_location=device, weights_only=False)
        resume_payload = payload
        raw_model = model.module if hasattr(model, "module") else model
        raw_model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        start_epoch = int(payload["epoch"]) + 1
        history_path = args.output_dir / "history.json"
        if history_path.exists():
            history = json.loads(history_path.read_text())
            best = min((record["val"]["loss"] for record in history), default=float("inf"))
    # A resumed run may extend the original training horizon (for example,
    # 30 -> 100 epochs). Loading that old cosine state would still decay to
    # zero at the old horizon. Preserve it only when the end epoch matches;
    # otherwise continue from the current optimizer LR with a fresh cosine
    # spanning exactly the remaining epochs.
    previous_end_epoch = None
    if resume_payload is not None:
        previous_end_epoch = resume_payload.get("schedule_end_epoch")
        if previous_end_epoch is None:
            previous_end_epoch = resume_payload.get("args", {}).get("epochs")
    def warmup_cosine(epoch_index):
        if args.warmup_epochs > 0 and epoch_index < args.warmup_epochs:
            return float(epoch_index + 1) / float(args.warmup_epochs)
        cosine_epochs = max(1, args.epochs - args.warmup_epochs)
        progress = min(1.0, max(0.0, (epoch_index - args.warmup_epochs) / cosine_epochs))
        minimum_factor = 1e-6 / args.lr
        return minimum_factor + (1.0 - minimum_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    if (resume_payload is not None and "scheduler" in resume_payload
            and previous_end_epoch == args.epochs):
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine)
        scheduler.load_state_dict(resume_payload["scheduler"])
        scheduler_mode = "resumed"
    else:
        remaining_epochs = max(1, args.epochs - start_epoch + 1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=remaining_epochs, eta_min=1e-6)
        if resume_payload:
            scheduler_mode = "restarted_for_extended_horizon"
        else:
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine)
            scheduler_mode = "warmup_cosine"
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        print(json.dumps({"parameters": parameters, "train_samples": len(train),
                          "val_samples": len(val), "test_samples": len(test), "world_size": world_size,
                          "global_batch": args.batch_size * world_size,
                          "scene_node_dim": scene_node_dim,
                          "task_node_dim": task_node_dim, "start_epoch": start_epoch,
                          "schedule_end_epoch": args.epochs,
                          "scheduler_mode": scheduler_mode,
                          "learning_rate": optimizer.param_groups[0]["lr"]}), flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        if train_sampler is not None: train_sampler.set_epoch(epoch)
        train_metrics = run_epoch(model, train_loader, device, optimizer,
                                  args.max_train_steps, args.graph_mask_probability)
        val_metrics = run_epoch(model, val_loader, device)
        scheduler.step()
        record = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
                  "train": train_metrics, "val": val_metrics}
        history.append(record)
        if rank == 0:
            print(json.dumps(record), flush=True)
            raw_model = model.module if hasattr(model, "module") else model
            payload = {"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(),
                       "scheduler": scheduler.state_dict(),
                       "schedule_end_epoch": args.epochs,
                       "epoch": epoch, "parameters": parameters, "args": vars(args)}
            torch.save(payload, args.output_dir / "latest.pt")
            if val_metrics["loss"] < best:
                best = val_metrics["loss"]; torch.save(payload, args.output_dir / "best.pt")
            (args.output_dir / "history.json").write_text(json.dumps(history, indent=2, default=str))
    if dist.is_initialized():
        dist.barrier()
    best_payload = torch.load(args.output_dir / "best.pt", map_location=device, weights_only=False)
    raw_model = model.module if hasattr(model, "module") else model
    raw_model.load_state_dict(best_payload["model"])
    test_metrics = {
        horizon: run_epoch(model, test_loader, device, force_horizon=index)
        for index, horizon in enumerate(("t+1", "t+2", "t+4"))
    }
    if rank == 0:
        final = {"best_epoch": best_payload["epoch"], "test": test_metrics}
        print(json.dumps(final), flush=True)
        (args.output_dir / "test_metrics.json").write_text(json.dumps(final, indent=2))
    if dist.is_initialized(): dist.destroy_process_group()


if __name__ == "__main__": main()
