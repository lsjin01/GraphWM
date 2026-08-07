import torch

from graph_world_model.independent_world_model import (
    IndependentObservationGraphWorldModel,
    IndependentWorldModelInput,
)
from graph_world_model.robocasa_benchmark_vla import FrozenWorldModelGraphTokenizer
from graph_world_model.types import GraphBatch


def _graph(batch, nodes):
    mask = torch.ones(batch, nodes, dtype=torch.bool)
    adjacency = torch.eye(nodes, dtype=torch.bool)[None].expand(batch, -1, -1).clone()
    return GraphBatch(
        node_features=torch.randn(batch, nodes, 32),
        edge_features=torch.zeros(batch, nodes, nodes, 6),
        adjacency=adjacency,
        node_types=torch.zeros(batch, nodes, dtype=torch.long),
        node_mask=mask,
    )


def test_future_graph_token_contract_and_frozen_wm():
    batch, scene_nodes, task_nodes = 2, 5, 4
    model = IndependentObservationGraphWorldModel(
        hidden_dim=32, num_heads=4, fusion_layers=1, message_passing_steps=1
    )
    tokenizer = FrozenWorldModelGraphTokenizer(model, token_dim=32)
    inputs = IndependentWorldModelInput(
        observation_tokens=torch.randn(batch, 3, 512),
        instruction_tokens=torch.randn(batch, 2, 768),
        scene_graph=_graph(batch, scene_nodes),
        task_graph=_graph(batch, task_nodes),
        task_scene_grounding=torch.zeros(batch, scene_nodes, task_nodes, dtype=torch.bool),
    )
    output = tokenizer(inputs)
    assert output.tokens.shape == (batch, 1 + scene_nodes + task_nodes, 32)
    assert output.mask.shape == output.tokens.shape[:2]
    assert all(not parameter.requires_grad for parameter in tokenizer.world_model.parameters())
