"""Causal graph-token bridge for the official RoboCasa Diffusion VLA.

This module deliberately does not read simulator state.  A deployable caller
must construct ``IndependentWorldModelInput`` from camera observations and an
instruction.  The frozen world model predicts a future hierarchical
scene-task graph, which is converted to tokens for a VLA cross-attention block.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from graph_world_model.independent_world_model import (
    IndependentObservationGraphWorldModel,
    IndependentWorldModelInput,
    SceneTaskGraphWorldModelOutput,
)


@dataclass
class FutureGraphTokens:
    """VLA-ready future graph tokens and their validity mask."""

    tokens: torch.Tensor
    mask: torch.Tensor
    prediction: SceneTaskGraphWorldModelOutput


class FrozenWorldModelGraphTokenizer(nn.Module):
    """Predict future graph state and expose typed scene/task graph tokens.

    Token order is ``[summary, scene nodes, task nodes]``.  Grounding edges
    inject task context into scene tokens before they are consumed by the VLA.
    The WM remains frozen while the small token projection can be optimized
    jointly with the action policy.
    """

    def __init__(
        self,
        world_model: IndependentObservationGraphWorldModel,
        token_dim: int = 512,
        scene_node_dim: int = 32,
        task_node_dim: int = 32,
    ) -> None:
        super().__init__()
        self.world_model = world_model.eval().requires_grad_(False)
        self.scene_projection = nn.Sequential(
            nn.Linear(scene_node_dim, token_dim), nn.LayerNorm(token_dim)
        )
        self.task_projection = nn.Sequential(
            nn.Linear(task_node_dim, token_dim), nn.LayerNorm(token_dim)
        )
        self.summary = nn.Parameter(torch.zeros(1, 1, token_dim))
        self.summary_attention = nn.MultiheadAttention(
            token_dim, num_heads=8, batch_first=True
        )
        self.output_norm = nn.LayerNorm(token_dim)
        nn.init.normal_(self.summary, std=0.02)

    @classmethod
    def from_checkpoint(
        cls, checkpoint_path: str | Path, token_dim: int = 512
    ) -> "FrozenWorldModelGraphTokenizer":
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        args = checkpoint.get("args", {})
        state = checkpoint.get("model", checkpoint.get("state_dict"))
        if state is None:
            raise KeyError("world-model checkpoint has no model/state_dict")
        # Old training runs did not serialize feature dimensions explicitly.
        # Weight shapes are the authoritative portable architecture contract.
        scene_node_dim = int(state["node_encoder.weight"].shape[1])
        task_node_dim = int(state["task_node_encoder.weight"].shape[1])
        edge_dim = int(state["edge_encoder.weight"].shape[1])
        task_edge_dim = int(state["task_edge_encoder.weight"].shape[1])
        observation_dim = int(state["observation_encoder.weight"].shape[1])
        instruction_dim = int(state["instruction_encoder.weight"].shape[1])
        model = IndependentObservationGraphWorldModel(
            node_dim=scene_node_dim,
            edge_dim=edge_dim,
            task_node_dim=task_node_dim,
            task_edge_dim=task_edge_dim,
            observation_dim=observation_dim,
            instruction_dim=instruction_dim,
            hidden_dim=int(args.get("hidden_dim", 512)),
            num_heads=int(args.get("num_heads", 8)),
            fusion_layers=int(args.get("layers", args.get("fusion_layers", 8))),
            message_passing_steps=int(args.get("message_passing_steps", 4)),
        )
        model.load_state_dict(state)
        return cls(
            model,
            token_dim=token_dim,
            scene_node_dim=scene_node_dim,
            task_node_dim=task_node_dim,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.world_model.eval()
        return self

    def forward(self, inputs: IndependentWorldModelInput) -> FutureGraphTokens:
        with torch.no_grad():
            prediction = self.world_model(inputs)

        scene_nodes = inputs.scene_graph.node_features + prediction.scene.node_delta
        task_nodes = inputs.task_graph.node_features + prediction.task.node_delta
        scene = self.scene_projection(scene_nodes)
        task = self.task_projection(task_nodes)

        # Soft predicted grounding provides an explicit scene<->task bridge.
        grounding = prediction.grounding_logits.sigmoid()
        grounding = grounding * inputs.task_graph.node_mask[:, None].to(grounding)
        grounded_task = torch.bmm(grounding, task)
        grounded_task = grounded_task / grounding.sum(-1, keepdim=True).clamp_min(1e-6)
        scene = scene + grounded_task

        nodes = torch.cat((scene, task), dim=1)
        mask = torch.cat(
            (inputs.scene_graph.node_mask, inputs.task_graph.node_mask), dim=1
        )
        summary = self.summary.expand(nodes.shape[0], -1, -1)
        summary, _ = self.summary_attention(
            summary, nodes, nodes, key_padding_mask=~mask, need_weights=False
        )
        tokens = self.output_norm(torch.cat((summary, nodes), dim=1))
        token_mask = torch.cat(
            (torch.ones(mask.shape[0], 1, dtype=torch.bool, device=mask.device), mask),
            dim=1,
        )
        return FutureGraphTokens(tokens=tokens, mask=token_mask, prediction=prediction)
