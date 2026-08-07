import numpy as np
import torch

from graph_world_model.data.goal_waypoint import subtask_goal_indices
from graph_world_model.goal_world_model import InstructionGoalGraphWorldModel
from graph_world_model.independent_world_model import (
    IndependentObservationGraphWorldModel,
    IndependentWorldModelInput,
)
from graph_world_model.losses import balanced_binary_cross_entropy, graph_world_model_loss
from graph_world_model.types import GraphBatch


def test_subtask_goal_is_first_frame_of_next_segment():
    goals, valid = subtask_goal_indices(np.array([0, 0, 1, 1, 1, 2, -1]))
    assert goals.tolist() == [2, 2, 5, 5, 5, 6, 6]
    assert valid.tolist() == [True, True, True, True, True, True, False]


def test_instruction_goal_model_backpropagates_without_action():
    b, n = 2, 8
    def graph():
        return GraphBatch(
            torch.randn(b, n, 32), torch.randn(b, n, n, 6),
            torch.eye(n, dtype=torch.bool).repeat(b, 1, 1),
            torch.randint(0, 5, (b, n)), torch.ones(b, n, dtype=torch.bool),
        )
    current, goal = graph(), graph()
    model = InstructionGoalGraphWorldModel(hidden_dim=32, message_passing_steps=1)
    output = model(current, torch.tensor([0, 2]))
    loss = graph_world_model_loss(output, current, goal)
    loss.total.backward()
    assert model.task_embedding.weight.grad is not None
    assert output.node_delta.shape == (b, n, 32)


def test_independent_world_model_uses_observation_graph_and_language():
    b, n, task_n, obs_tokens, text_tokens = 2, 6, 7, 4, 5
    scene_graph = GraphBatch(
        torch.randn(b, n, 32), torch.randn(b, n, n, 6),
        torch.eye(n, dtype=torch.bool).repeat(b, 1, 1),
        torch.randint(0, 5, (b, n)), torch.ones(b, n, dtype=torch.bool),
    )
    task_graph = GraphBatch(
        torch.randn(b, task_n, 20), torch.randn(b, task_n, task_n, 4),
        torch.eye(task_n, dtype=torch.bool).repeat(b, 1, 1),
        torch.randint(0, 4, (b, task_n)), torch.ones(b, task_n, dtype=torch.bool),
    )
    grounding = torch.zeros(b, n, task_n, dtype=torch.bool)
    grounding[:, 1, 2] = True
    inputs = IndependentWorldModelInput(
        observation_tokens=torch.randn(b, obs_tokens, 48),
        instruction_tokens=torch.randn(b, text_tokens, 24),
        scene_graph=scene_graph,
        task_graph=task_graph,
        task_scene_grounding=grounding,
    )
    model = IndependentObservationGraphWorldModel(
        observation_dim=48, instruction_dim=24, task_node_dim=20,
        task_edge_dim=4, hidden_dim=32,
        num_heads=4, fusion_layers=1, message_passing_steps=1, dropout=0.0,
    )
    output = model(inputs)
    assert output.scene.node_delta.shape == (b, n, 32)
    assert output.scene.edge_logits.shape == (b, n, n)
    assert output.task.node_delta.shape == (b, task_n, 20)
    assert output.task.edge_logits.shape == (b, task_n, task_n)
    assert output.grounding_logits.shape == (b, n, task_n)
    (output.scene.node_delta.sum() + output.task.node_delta.sum()).backward()
    assert model.observation_encoder.weight.grad is not None
    assert model.instruction_encoder.weight.grad is not None
    assert model.task_node_encoder.weight.grad is not None


def test_balanced_graph_bce_prevents_all_negative_gradient_dominance():
    logits = torch.zeros(10, requires_grad=True)
    target = torch.tensor([1.0] + [0.0] * 9)
    balanced_binary_cross_entropy(logits, target).backward()
    positive_force = logits.grad[0].abs()
    total_negative_force = logits.grad[1:].abs().sum()
    assert torch.allclose(positive_force, total_negative_force)
