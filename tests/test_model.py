import torch

from graph_world_model.losses import graph_world_model_loss
from graph_world_model.model import GraphWorldModel
from graph_world_model.types import GraphBatch


def make_graph(batch: int = 2, nodes: int = 6) -> GraphBatch:
    adjacency = torch.eye(nodes, dtype=torch.bool).repeat(batch, 1, 1)
    adjacency[:, :-1, 1:] |= torch.eye(nodes - 1, dtype=torch.bool)
    adjacency[:, 1:, :-1] |= torch.eye(nodes - 1, dtype=torch.bool)
    return GraphBatch(
        node_features=torch.randn(batch, nodes, 32),
        edge_features=torch.randn(batch, nodes, nodes, 6),
        adjacency=adjacency,
        node_types=torch.randint(0, 4, (batch, nodes)),
        node_mask=torch.ones(batch, nodes, dtype=torch.bool),
    )


def test_selected_delta_is_scattered_to_full_graph():
    graph = make_graph()
    model = GraphWorldModel(context_topk=3)
    output = model(graph, torch.randn(2, 12))
    assert output.node_delta.shape == graph.node_features.shape
    assert output.selected_indices.shape == (2, 3)
    selected = torch.zeros(2, 6, dtype=torch.bool)
    selected.scatter_(1, output.selected_indices, True)
    assert torch.equal(output.node_delta[~selected], torch.zeros_like(output.node_delta[~selected]))


def test_loss_backpropagates_to_selector_and_world_model():
    current = make_graph()
    future = make_graph()
    model = GraphWorldModel(context_topk=4)
    output = model(current, torch.randn(2, 12))
    loss = graph_world_model_loss(output, current, future)
    loss.total.backward()
    assert model.selector.score[-1].weight.grad is not None
    assert model.node_delta_head[-1].weight.grad is not None


def test_unselected_edges_use_identity_transition():
    graph = make_graph(batch=1)
    model = GraphWorldModel(context_topk=3)
    output = model(graph, torch.randn(1, 12))
    selected = output.selected_indices[0]
    unselected = next(index for index in range(6) if index not in selected.tolist())
    predicted = output.edge_logits[0, unselected].sigmoid() >= 0.5
    assert torch.equal(predicted, graph.adjacency[0, unselected])
