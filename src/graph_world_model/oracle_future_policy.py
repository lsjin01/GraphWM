"""Oracle-future graph adapters for the RoboCasa diffusion-policy ablation.

These policies intentionally consume the recorded G(t+1).  They are an
offline/privileged feasibility upper bound, not a causal deployment policy.
"""

from __future__ import annotations

import math
import torch
from torch import nn

from diffusion_policy.policy.diffusion_transformer_hybrid_image_policy import (
    DiffusionTransformerHybridImagePolicy,
)

from graph_world_model.goal_world_model import InstructionGoalGraphWorldModel
from graph_world_model.types import GraphBatch


VARIANTS = {
    "residual_gate",
    "graph_token",
    "future_delta",
    "residual_gate_graph_token",
    "graph_token_future_delta",
}


class OracleFutureGraphConditioner(nn.Module):
    """Fuse task graph, G(t), and privileged G(t+1) without predicting G(t+1)."""

    def __init__(self, obs_dim: int, graph_dim: int, hidden_dim: int,
                 max_nodes: int, max_scene_nodes: int, scene_node_dim: int,
                 n_head: int, variant: str, open_residual: bool = False):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown oracle graph variant: {variant}")
        self.variant = variant
        self.max_nodes = int(max_nodes)
        self.max_scene_nodes = int(max_scene_nodes)
        self.uses_tokens = "graph_token" in variant
        self.uses_delta = "future_delta" in variant
        self.uses_residual = variant in {
            "residual_gate", "future_delta", "residual_gate_graph_token"
        }

        self.task_proj = nn.Linear(graph_dim, hidden_dim)
        self.task_pos = nn.Parameter(torch.zeros(1, max_nodes, hidden_dim))
        self.task_attn = nn.MultiheadAttention(hidden_dim, n_head, batch_first=True)
        self.scene_proj = nn.Linear(scene_node_dim, hidden_dim)
        self.delta_proj = nn.Linear(scene_node_dim, hidden_dim)
        self.scene_pos = nn.Parameter(torch.zeros(1, max_scene_nodes, hidden_dim))
        self.message = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.scene_norm = nn.LayerNorm(hidden_dim)
        self.scene_task_attn = nn.MultiheadAttention(
            hidden_dim, n_head, batch_first=True)
        self.relation_proj = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.out_proj = nn.Linear(hidden_dim, obs_dim)
        self.token_out = nn.Linear(hidden_dim, obs_dim)
        if open_residual:
            if not self.uses_residual:
                raise ValueError("open_residual requires a residual fusion variant")
            self.gate = nn.Parameter(torch.full((obs_dim,), math.atanh(0.5)))
        else:
            self.gate = nn.Parameter(torch.zeros(()))
        nn.init.normal_(self.task_pos, std=0.02)
        nn.init.normal_(self.scene_pos, std=0.02)

    def _encode_scene(self, values, adjacency, projector):
        values = projector(values) + self.scene_pos[:, None, :values.shape[2]]
        adjacency = adjacency.clamp(0, 1)
        neighbor = torch.matmul(adjacency, values)
        neighbor = neighbor / adjacency.sum(-1, keepdim=True).clamp_min(1)
        return self.scene_norm(values + self.message(torch.cat([values, neighbor], -1)))

    def forward(self, obs, plan, mask, task_adj, scene_nodes, scene_adj,
                future_scene_nodes=None, future_scene_adj=None,
                future_scene_valid=None, graph_stage=None, action_context=None,
                apply_world_residual=True, return_aux=False):
        del graph_stage, action_context, apply_world_residual, future_scene_valid
        if future_scene_nodes is None or future_scene_adj is None:
            raise RuntimeError(
                "Oracle-future policy requires G(t+1); refusing to substitute G(t).")
        if plan.shape[1] > self.max_nodes:
            raise ValueError("Task graph exceeds configured max_nodes")
        if scene_nodes.shape[2] != self.max_scene_nodes:
            raise ValueError("Scene graph does not have stable configured slots")

        plan = plan.to(obs)
        mask = mask.to(device=obs.device, dtype=torch.bool)
        task = self.task_proj(plan) + self.task_pos[:, :plan.shape[1]]
        task = task * mask.unsqueeze(-1)

        current_nodes = scene_nodes.to(obs)
        current_adj = scene_adj.to(obs)
        future_nodes = future_scene_nodes.to(obs)
        future_adj = future_scene_adj.to(obs)
        current = self._encode_scene(current_nodes, current_adj, self.scene_proj)
        if self.uses_delta:
            graph = current + self._encode_scene(
                future_nodes - current_nodes, (future_adj != current_adj).to(obs),
                self.delta_proj)
        else:
            graph = self._encode_scene(future_nodes, future_adj, self.scene_proj)

        bsz, steps, nodes, width = graph.shape
        flat = graph.reshape(bsz * steps, nodes, width)
        flat_task = task[:, None].expand(-1, steps, -1, -1).reshape(
            bsz * steps, task.shape[1], width)
        flat_mask = mask[:, None].expand(-1, steps, -1).reshape(bsz * steps, -1)
        grounded, _ = self.scene_task_attn(
            flat, flat_task, flat_task, key_padding_mask=~flat_mask,
            need_weights=False)
        graph = (flat + grounded).reshape(bsz, steps, nodes, width)
        pooled = graph.mean(2)

        conditioned = obs
        if self.uses_residual:
            conditioned = obs + torch.tanh(self.gate) * self.out_proj(pooled)
        if self.uses_tokens:
            # Match the existing token-policy contract exactly: 1 + 3N tokens.
            latest = graph[:, -1]
            current_latest = current[:, -1]
            neighbor = torch.matmul(future_adj[:, -1].clamp(0, 1), latest)
            neighbor = neighbor / future_adj[:, -1].sum(-1, keepdim=True).clamp_min(1)
            relations = self.relation_proj(torch.cat([latest, neighbor], -1))
            query = obs[:, -1:].new_zeros((bsz, 1, width))
            active, _ = self.task_attn(
                query, task, task, key_padding_mask=~mask, need_weights=False)
            tokens = torch.cat([active, current_latest, relations, latest], dim=1)
            projected_graph_tokens = self.token_out(tokens)
            if __import__("os").environ.get("GWM_VIZ_TRACE", "0") == "1":
                # Exact token block concatenated to the diffusion condition.
                self._viz_graph_tokens = (
                    projected_graph_tokens.detach().cpu().numpy())
            conditioned = torch.cat([conditioned, projected_graph_tokens], dim=1)

        auxiliary = obs.new_zeros(())
        return (conditioned, auxiliary) if return_aux else conditioned


class OracleFutureDiffusionPolicy(DiffusionTransformerHybridImagePolicy):
    """Same diffusion backbone as the published baseline, with oracle fusion."""

    def __init__(self, *args, graph_conditioning=None, **kwargs):
        if not graph_conditioning or not graph_conditioning.get("enabled", False):
            raise ValueError("OracleFutureDiffusionPolicy requires graph conditioning")
        variant = graph_conditioning.get("oracle_variant")
        if variant not in VARIANTS:
            raise ValueError(f"oracle_variant must be one of {sorted(VARIANTS)}")
        expects_tokens = "graph_token" in variant
        configured_tokens = bool(graph_conditioning.get("token_fusion", False))
        if expects_tokens != configured_tokens:
            raise ValueError(
                f"token_fusion={configured_tokens} is inconsistent with {variant}")
        super().__init__(*args, graph_conditioning=graph_conditioning, **kwargs)
        self.graph_conditioner = OracleFutureGraphConditioner(
            obs_dim=self.obs_feature_dim,
            graph_dim=graph_conditioning.get("graph_dim", 384),
            hidden_dim=graph_conditioning.get("hidden_dim", 256),
            max_nodes=graph_conditioning.get("max_nodes", 24),
            max_scene_nodes=graph_conditioning.get("max_scene_nodes", 8),
            scene_node_dim=graph_conditioning.get("scene_node_dim", 32),
            n_head=graph_conditioning.get("n_head", 4),
            variant=variant,
        )
        self.graph_world_model_weight = 0.0


class PredictedGoalGraphConditioner(nn.Module):
    """Generate a causal goal graph with a frozen world model, then fuse it."""

    def __init__(self, checkpoint_path: str, fusion_variant: str = "graph_token",
                 **fusion_kwargs):
        super().__init__()
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model_args = checkpoint.get("args", {})
        self.world_model = InstructionGoalGraphWorldModel(
            hidden_dim=int(model_args.get("hidden_dim", 192)))
        self.world_model.load_state_dict(checkpoint["model"])
        self.world_model.requires_grad_(False)
        self.world_model.eval()
        self.fusion = OracleFutureGraphConditioner(
            variant=fusion_variant,
            open_residual=(fusion_variant == "residual_gate_graph_token"),
            **fusion_kwargs)

    def train(self, mode: bool = True):
        super().train(mode)
        self.world_model.eval()
        return self

    def _predict(self, nodes, adjacency, graph_stage):
        batch, steps, count, width = nodes.shape
        flat_nodes = nodes.reshape(batch * steps, count, width)
        flat_adj = adjacency.reshape(batch * steps, count, count).bool()
        edge_features = flat_nodes.new_zeros(batch * steps, count, count, 6)
        edge_features[..., 0] = flat_adj.to(flat_nodes)
        node_types = flat_nodes[..., :5].argmax(-1)
        graph = GraphBatch(
            node_features=flat_nodes,
            edge_features=edge_features,
            adjacency=flat_adj,
            node_types=node_types,
            node_mask=torch.ones(
                batch * steps, count, dtype=torch.bool, device=nodes.device),
        )
        if graph_stage is None:
            task = torch.zeros(batch * steps, dtype=torch.long, device=nodes.device)
        else:
            stage = graph_stage.to(nodes)
            if stage.ndim == 2:
                stage = stage[:, None].expand(-1, steps, -1)
            task = stage.argmax(-1).reshape(-1).long()
            task[stage.reshape(-1, stage.shape[-1]).sum(-1) <= 0] = -1
        with torch.no_grad():
            prediction = self.world_model(graph, task)
            future_nodes = flat_nodes + prediction.node_delta
            future_adj = prediction.edge_logits.sigmoid() >= 0.5
        if __import__("os").environ.get("GWM_VIZ_TRACE", "0") == "1":
            self._viz_future_graph = {
                "scene_nodes": future_nodes.reshape(
                    batch, steps, count, width)[:, -1].detach().cpu().numpy(),
                "scene_adj": future_adj.reshape(
                    batch, steps, count, count)[:, -1].detach().cpu().numpy(),
            }
        return (
            future_nodes.reshape(batch, steps, count, width),
            future_adj.reshape(batch, steps, count, count).to(adjacency),
        )

    def forward(self, obs, plan, mask, task_adj, scene_nodes, scene_adj,
                future_scene_nodes=None, future_scene_adj=None,
                future_scene_valid=None, graph_stage=None, **kwargs):
        del future_scene_nodes, future_scene_adj, future_scene_valid
        predicted_nodes, predicted_adj = self._predict(
            scene_nodes.to(obs), scene_adj.to(obs), graph_stage)
        result = self.fusion(
            obs, plan, mask, task_adj, scene_nodes, scene_adj,
            future_scene_nodes=predicted_nodes,
            future_scene_adj=predicted_adj,
            graph_stage=graph_stage,
            **kwargs,
        )
        if hasattr(self.fusion, "_viz_graph_tokens"):
            self._viz_graph_tokens = self.fusion._viz_graph_tokens
        return result


class PredictedGoalGraphDiffusionPolicy(DiffusionTransformerHybridImagePolicy):
    """VLA conditioned on a causally predicted subtask-completion graph."""

    def __init__(self, *args, graph_conditioning=None, **kwargs):
        if not graph_conditioning or not graph_conditioning.get("enabled", False):
            raise ValueError("PredictedGoalGraphDiffusionPolicy requires graph conditioning")
        checkpoint_path = graph_conditioning.get("goal_world_model_checkpoint")
        if not checkpoint_path:
            raise ValueError("goal_world_model_checkpoint is required")
        if not graph_conditioning.get("token_fusion", False):
            raise ValueError("predicted goal graph policy requires token_fusion=true")
        fusion_variant = graph_conditioning.get(
            "predicted_fusion_variant", "graph_token")
        if fusion_variant not in {"graph_token", "residual_gate_graph_token"}:
            raise ValueError(f"Unsupported predicted_fusion_variant: {fusion_variant}")
        super().__init__(*args, graph_conditioning=graph_conditioning, **kwargs)
        self.graph_conditioner = PredictedGoalGraphConditioner(
            checkpoint_path=checkpoint_path,
            fusion_variant=fusion_variant,
            obs_dim=self.obs_feature_dim,
            graph_dim=graph_conditioning.get("graph_dim", 384),
            hidden_dim=graph_conditioning.get("hidden_dim", 256),
            max_nodes=graph_conditioning.get("max_nodes", 24),
            max_scene_nodes=graph_conditioning.get("max_scene_nodes", 8),
            scene_node_dim=graph_conditioning.get("scene_node_dim", 32),
            n_head=graph_conditioning.get("n_head", 4),
        )
        self.graph_world_model_weight = 0.0
