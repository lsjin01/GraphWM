from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from graph_world_model.model import GraphWorldModelOutput
from graph_world_model.types import GraphBatch


@dataclass
class GraphWorldModelLoss:
    total: torch.Tensor
    node_delta: torch.Tensor
    edge: torch.Tensor
    affected: torch.Tensor


@dataclass
class SceneTaskWorldModelLoss:
    total: torch.Tensor
    scene: GraphWorldModelLoss
    task: GraphWorldModelLoss
    grounding: torch.Tensor


def balanced_binary_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    max_pos_weight: float = 20.0,
) -> torch.Tensor:
    """BCE that prevents sparse graph relations collapsing to all-negative."""
    target = target.float()
    positives = target.sum()
    negatives = target.numel() - positives
    pos_weight = (negatives / positives.clamp_min(1.0)).clamp(1.0, max_pos_weight).detach()
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)


def graph_world_model_loss(
    output: GraphWorldModelOutput,
    current: GraphBatch,
    future: GraphBatch,
    *,
    node_delta_weight: float = 1.0,
    edge_weight: float = 1.0,
    affected_weight: float = 0.5,
    unchanged_weight: float = 0.1,
    change_epsilon: float = 1e-4,
) -> GraphWorldModelLoss:
    target_delta = future.node_features - current.node_features
    node_changed = target_delta.abs().amax(-1) > change_epsilon
    edge_changed = future.adjacency != current.adjacency
    affected_target = node_changed | edge_changed.any(-1) | edge_changed.any(-2)
    valid_nodes = current.node_mask
    weights = torch.where(node_changed, 1.0, unchanged_weight) * valid_nodes
    node_loss = (
        (output.node_delta - target_delta).square().mean(-1) * weights
    ).sum() / weights.sum().clamp_min(1.0)
    valid_pairs = valid_nodes[:, :, None] & valid_nodes[:, None, :]
    diagonal = torch.eye(valid_pairs.shape[-1], dtype=torch.bool,
                         device=valid_pairs.device).unsqueeze(0)
    valid_pairs = valid_pairs & ~diagonal
    edge_loss = balanced_binary_cross_entropy(
        output.edge_logits[valid_pairs],
        future.adjacency.float()[valid_pairs],
    )
    affected_loss = balanced_binary_cross_entropy(
        output.affected_logits[valid_nodes],
        affected_target.float()[valid_nodes],
    )
    total = (
        node_delta_weight * node_loss
        + edge_weight * edge_loss
        + affected_weight * affected_loss
    )
    return GraphWorldModelLoss(total, node_loss, edge_loss, affected_loss)


def scene_task_world_model_loss(
    output,
    current_scene: GraphBatch,
    target_scene: GraphBatch,
    current_task: GraphBatch,
    target_task: GraphBatch,
    target_grounding: torch.Tensor,
    *,
    scene_weight: float = 1.0,
    task_weight: float = 1.0,
    grounding_weight: float = 0.5,
) -> SceneTaskWorldModelLoss:
    """Joint loss for the independent scene-task graph world model."""
    scene = graph_world_model_loss(output.scene, current_scene, target_scene)
    task = graph_world_model_loss(output.task, current_task, target_task)
    valid = current_scene.node_mask[:, :, None] & current_task.node_mask[:, None, :]
    grounding = balanced_binary_cross_entropy(
        output.grounding_logits[valid], target_grounding.float()[valid]
    )
    total = scene_weight * scene.total + task_weight * task.total + grounding_weight * grounding
    return SceneTaskWorldModelLoss(total, scene, task, grounding)
