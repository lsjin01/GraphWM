from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from graph_world_model.selection import ActionAffectedSubgraphSelector
from graph_world_model.types import GraphBatch


@dataclass
class GraphWorldModelOutput:
    node_delta: torch.Tensor
    edge_logits: torch.Tensor
    affected_logits: torch.Tensor
    selected_indices: torch.Tensor

    def apply(self, graph: GraphBatch) -> GraphBatch:
        next_nodes = graph.node_features + self.node_delta
        next_adjacency = (self.edge_logits.sigmoid() >= 0.5) & (
            graph.node_mask[:, :, None] & graph.node_mask[:, None, :]
        )
        return GraphBatch(
            node_features=next_nodes,
            edge_features=graph.edge_features,
            adjacency=next_adjacency,
            node_types=graph.node_types,
            node_mask=graph.node_mask,
        )


class GraphWorldModel(nn.Module):
    """Encode an action-selected subgraph and predict sparse graph deltas."""

    def __init__(
        self,
        node_dim: int = 32,
        edge_dim: int = 6,
        action_dim: int = 12,
        hidden_dim: int = 128,
        num_node_types: int = 4,
        message_passing_steps: int = 3,
        context_topk: int = 4,
    ) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.selector = ActionAffectedSubgraphSelector(
            node_dim, action_dim, hidden_dim, context_topk
        )
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.edge_encoder = nn.Linear(edge_dim, hidden_dim)
        self.action_encoder = nn.Linear(action_dim, hidden_dim)
        self.type_embedding = nn.Embedding(num_node_types, hidden_dim)
        self.message_passing_steps = message_passing_steps
        self.message = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update = nn.GRUCell(hidden_dim, hidden_dim)
        self.node_delta_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, node_dim),
        )
        self.edge_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, graph: GraphBatch, action: torch.Tensor) -> GraphWorldModelOutput:
        selected = self.selector(graph, action)
        state = self.node_encoder(selected.node_features)
        state = state + self.type_embedding(selected.node_types)
        action_state = self.action_encoder(action)
        edge_state = self.edge_encoder(selected.edge_features)
        batch, nodes, hidden = state.shape

        for _ in range(self.message_passing_steps):
            sender = state[:, :, None, :].expand(-1, -1, nodes, -1)
            receiver = state[:, None, :, :].expand(-1, nodes, -1, -1)
            action_pair = action_state[:, None, None, :].expand(-1, nodes, nodes, -1)
            messages = self.message(
                torch.cat([sender, receiver, edge_state, action_pair], dim=-1)
            )
            messages = messages * selected.adjacency.unsqueeze(-1)
            messages = messages.sum(dim=1) / selected.adjacency.sum(dim=1).clamp_min(1).unsqueeze(-1)
            state = self.update(messages.reshape(-1, hidden), state.reshape(-1, hidden))
            state = state.reshape(batch, nodes, hidden)

        selected_delta = self.node_delta_head(state) * selected.node_mask.unsqueeze(-1)
        full_delta = torch.zeros_like(graph.node_features)
        full_delta.scatter_(
            1,
            selected.original_indices.unsqueeze(-1).expand_as(selected_delta),
            selected_delta,
        )

        sender = state[:, :, None, :].expand(-1, -1, nodes, -1)
        receiver = state[:, None, :, :].expand(-1, nodes, -1, -1)
        edge_logits_selected = self.edge_head(
            torch.cat([sender, receiver, action_state[:, None, None, :].expand_as(sender)], -1)
        ).squeeze(-1)
        # Unselected topology is an identity transition; selected pairs may change.
        full_edge_logits = torch.where(
            graph.adjacency,
            torch.full_like(graph.adjacency, 20.0, dtype=state.dtype),
            torch.full_like(graph.adjacency, -20.0, dtype=state.dtype),
        )
        batch_index = torch.arange(batch, device=state.device)[:, None, None]
        rows = selected.original_indices[:, :, None].expand(-1, -1, nodes)
        cols = selected.original_indices[:, None, :].expand(-1, nodes, -1)
        full_edge_logits[batch_index, rows, cols] = edge_logits_selected

        return GraphWorldModelOutput(
            node_delta=full_delta,
            edge_logits=full_edge_logits,
            affected_logits=selected.affected_logits,
            selected_indices=selected.original_indices,
        )
