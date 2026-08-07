"""Current-scene graph fusion variants for the fair diffusion ablation."""

from __future__ import annotations

import math
import torch
from torch import nn

from diffusion_policy.policy.diffusion_transformer_hybrid_image_policy import (
    DiffusionTransformerHybridImagePolicy,
    TaskGraphConditioner,
    TokenGraphConditioner,
)


class OpenResidualConditioner(TaskGraphConditioner):
    """Channel-wise residual gate initialized at 0.5 instead of scalar zero."""

    def __init__(self, *args, obs_dim: int, **kwargs):
        super().__init__(*args, obs_dim=obs_dim, **kwargs)
        initial = math.atanh(0.5)
        self.gate = nn.Parameter(torch.full((obs_dim,), initial))


class CombinedCurrentGraphConditioner(nn.Module):
    """Apply open residual fusion and explicit graph tokens simultaneously."""

    def __init__(self, **kwargs):
        super().__init__()
        residual_kwargs = dict(kwargs)
        residual_kwargs.update(use_graph_residual=True, action_conditioned=False)
        self.residual = OpenResidualConditioner(**residual_kwargs)
        self.tokens = TokenGraphConditioner(**kwargs)

    def forward(self, obs, plan, mask, task_adj, scene_nodes, scene_adj,
                future_scene_nodes=None, future_scene_adj=None,
                future_scene_valid=None, graph_stage=None, action_context=None,
                apply_world_residual=True, return_aux=False):
        shared = dict(
            future_scene_nodes=future_scene_nodes,
            future_scene_adj=future_scene_adj,
            future_scene_valid=future_scene_valid,
            action_context=action_context,
            apply_world_residual=apply_world_residual,
            return_aux=True,
        )
        residual_obs, residual_loss = self.residual(
            obs, plan, mask, task_adj, scene_nodes, scene_adj, **shared)
        token_obs, token_loss = self.tokens(
            obs, plan, mask, task_adj, scene_nodes, scene_adj,
            graph_stage=graph_stage, **shared)
        # Token conditioner returns [visual observations, graph tokens].
        combined = torch.cat([residual_obs, token_obs[:, obs.shape[1]:]], dim=1)
        loss = residual_loss + token_loss
        return (combined, loss) if return_aux else combined


class CurrentGraphFusionDiffusionPolicy(DiffusionTransformerHybridImagePolicy):
    """Same backbone with either open-residual or combined current-G(t) fusion."""

    def __init__(self, *args, graph_conditioning=None, **kwargs):
        if not graph_conditioning or not graph_conditioning.get("enabled", False):
            raise ValueError("Current graph fusion requires graph conditioning")
        variant = graph_conditioning.get("fusion_variant")
        if variant not in {"open_residual", "open_residual_graph_token"}:
            raise ValueError(f"Unsupported fusion_variant: {variant}")
        expects_tokens = variant == "open_residual_graph_token"
        if bool(graph_conditioning.get("token_fusion", False)) != expects_tokens:
            raise ValueError("token_fusion does not match fusion_variant")
        super().__init__(*args, graph_conditioning=graph_conditioning, **kwargs)
        common = dict(
            obs_dim=self.obs_feature_dim,
            graph_dim=graph_conditioning.get("graph_dim", 384),
            hidden_dim=graph_conditioning.get("hidden_dim", 256),
            max_nodes=graph_conditioning.get("max_nodes", 24),
            n_head=graph_conditioning.get("n_head", 4),
            mode=graph_conditioning.get("mode", "plan"),
            use_world_model=False,
            scene_node_dim=graph_conditioning.get("scene_node_dim", 32),
            max_scene_nodes=graph_conditioning.get("max_scene_nodes", 8),
            action_dim=self.action_dim,
            event_weight=0.0,
        )
        if variant == "open_residual":
            self.graph_conditioner = OpenResidualConditioner(
                **common, use_graph_residual=True, action_conditioned=False)
        else:
            self.graph_conditioner = CombinedCurrentGraphConditioner(**common)
        self.graph_world_model_weight = 0.0

