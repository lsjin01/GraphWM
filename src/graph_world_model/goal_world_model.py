"""Instruction-conditioned graph waypoint model.

Unlike the action-conditioned dynamics model, this module predicts the scene
graph that should hold when the active subtask is completed.  It therefore
models an intended graph waypoint, not the physically exact next frame.
"""

from __future__ import annotations

import torch
from torch import nn

from graph_world_model.model import GraphWorldModelOutput
from graph_world_model.types import GraphBatch


class InstructionGoalGraphWorldModel(nn.Module):
    """Predict a subtask-completion graph without conditioning on an action."""

    def __init__(
        self,
        node_dim: int = 32,
        edge_dim: int = 6,
        hidden_dim: int = 192,
        num_node_types: int = 5,
        num_tasks: int = 8,
        num_instructions: int = 1,
        message_passing_steps: int = 4,
    ) -> None:
        super().__init__()
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.edge_encoder = nn.Linear(edge_dim, hidden_dim)
        self.type_embedding = nn.Embedding(num_node_types, hidden_dim)
        # Index 0 is reserved for terminal / unknown subtask.
        self.task_embedding = nn.Embedding(num_tasks + 1, hidden_dim)
        self.instruction_embedding = nn.Embedding(num_instructions, hidden_dim)
        self.message_passing_steps = message_passing_steps
        self.message = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update = nn.GRUCell(hidden_dim, hidden_dim)
        self.node_delta_head = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(), nn.Linear(hidden_dim, node_dim),
        )
        self.edge_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1)
        )
        self.affected_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))

    def forward(
        self,
        graph: GraphBatch,
        active_task: torch.Tensor,
        instruction_id: torch.Tensor | None = None,
    ) -> GraphWorldModelOutput:
        graph.validate()
        batch, nodes, _ = graph.node_features.shape
        if instruction_id is None:
            instruction_id = torch.zeros(batch, dtype=torch.long, device=active_task.device)
        # Dataset task ids are -1..K-1; embedding ids are 0..K.
        task_context = self.task_embedding((active_task.long() + 1).clamp_min(0))
        context = task_context + self.instruction_embedding(instruction_id.long())
        state = self.node_encoder(graph.node_features) + self.type_embedding(graph.node_types)
        state = state + context[:, None, :]
        edge_state = self.edge_encoder(graph.edge_features)

        for _ in range(self.message_passing_steps):
            sender = state[:, :, None, :].expand(-1, -1, nodes, -1)
            receiver = state[:, None, :, :].expand(-1, nodes, -1, -1)
            pair_context = context[:, None, None, :].expand(-1, nodes, nodes, -1)
            messages = self.message(torch.cat((sender, receiver, edge_state, pair_context), -1))
            valid_edges = graph.adjacency & graph.node_mask[:, :, None] & graph.node_mask[:, None, :]
            messages = messages * valid_edges.unsqueeze(-1)
            messages = messages.sum(1) / valid_edges.sum(1).clamp_min(1).unsqueeze(-1)
            state = self.update(messages.reshape(-1, state.shape[-1]), state.reshape(-1, state.shape[-1]))
            state = state.reshape(batch, nodes, -1)

        node_delta = self.node_delta_head(state) * graph.node_mask.unsqueeze(-1)
        sender = state[:, :, None, :].expand(-1, -1, nodes, -1)
        receiver = state[:, None, :, :].expand(-1, nodes, -1, -1)
        pair_context = context[:, None, None, :].expand(-1, nodes, nodes, -1)
        edge_logits = self.edge_head(torch.cat((sender, receiver, pair_context), -1)).squeeze(-1)
        return GraphWorldModelOutput(
            node_delta=node_delta,
            edge_logits=edge_logits,
            affected_logits=self.affected_head(state).squeeze(-1),
            selected_indices=torch.arange(nodes, device=state.device)[None].expand(batch, -1),
        )
