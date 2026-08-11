from pathlib import Path

import torch
from torch import nn
from transformers.feature_extraction_utils import BatchFeature

from graph_world_model.groot_oracle_graph import (
    GR00TOracleGraphAdapter,
    GraphVariationEncoder,
    GraphResidualFusion,
    OracleSceneTaskGraphEncoder,
    TypedNodeGraphEncoder,
    build_oracle_graph_encoder,
    _encode_graph_tokens_and_mask,
    _prepare_graph_inputs,
    load_oracle_graph_frame,
)


ROOT = Path(__file__).parents[1]
GRAPH = ROOT / "outputs/graph_gt/PrepareCoffee/episode_000000.graph_gt.json.gz"


def test_oracle_graph_frame_preserves_hierarchy_edges_and_grounding():
    item = load_oracle_graph_frame(GRAPH, 0)
    assert item["oracle_scene_features"].shape == (8, 11)
    assert item["oracle_task_features"].shape == (9, 6)
    assert item["oracle_scene_mask"].sum() == 8
    assert item["oracle_task_mask"].sum() == 9
    assert (item["oracle_task_edges"] == 1).sum() == 8
    assert (item["oracle_task_edges"] == 2).sum() == 3
    assert item["oracle_grounding"].sum() == 6
    # Active primitive plus instruction/activity/composite/atomic ancestors.
    assert item["oracle_task_features"][:, 3].sum() == 5


def test_graph_encoder_returns_8_finite_groot_tokens():
    item = load_oracle_graph_frame(GRAPH, 300)
    batch = {key: torch.from_numpy(value).unsqueeze(0) for key, value in item.items()}
    encoder = OracleSceneTaskGraphEncoder(output_dim=2048, num_graph_tokens=8)
    tokens = encoder(batch)
    assert tokens.shape == (1, 8, 2048)
    assert torch.isfinite(tokens).all()


def test_adapter_appends_graph_tokens_and_attention_mask():
    class FakeBackbone(nn.Module):
        def forward(self, _):
            return BatchFeature(
                data={
                    "backbone_features": torch.zeros(1, 7, 2048),
                    "backbone_attention_mask": torch.ones(1, 7, dtype=torch.long),
                }
            )

    class FakeActionHead(nn.Module):
        def forward(self, backbone, _):
            assert backbone.backbone_features.shape == (1, 15, 2048)
            assert backbone.backbone_attention_mask.shape == (1, 15)
            return BatchFeature(data={"loss": backbone.backbone_features.mean()})

    class FakeBase(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = object()
            self.backbone = FakeBackbone()
            self.action_head = FakeActionHead()

        def prepare_input(self, inputs):
            return BatchFeature(data={}), BatchFeature(data={})

        def validate_data(self, *args, **kwargs):
            return None

    item = load_oracle_graph_frame(GRAPH, 0)
    batch = {key: torch.from_numpy(value).unsqueeze(0) for key, value in item.items()}
    output = GR00TOracleGraphAdapter(FakeBase())(batch)
    assert torch.isfinite(output.loss)



def test_typed_graph_variants_match_capacity_parameters_and_zero_gate():
    item = load_oracle_graph_frame(GRAPH, 300)
    batch = {key: torch.from_numpy(value).unsqueeze(0) for key, value in item.items()}
    nodes = TypedNodeGraphEncoder(output_dim=128, hidden_size=64, use_relations=False)
    relational = TypedNodeGraphEncoder(output_dim=128, hidden_size=64, use_relations=True)
    assert sum(p.numel() for p in nodes.parameters()) == sum(
        p.numel() for p in relational.parameters()
    )
    for encoder in (nodes, relational):
        tokens, mask = _encode_graph_tokens_and_mask(encoder, batch)
        assert tokens.shape == (1, 17, 128)
        assert mask.shape == (1, 17)
        assert mask.sum() == batch["oracle_scene_mask"].sum() + batch["oracle_task_mask"].sum()
        assert torch.count_nonzero(tokens) == 0


def test_only_relational_variant_responds_to_edges_and_grounding():
    item = load_oracle_graph_frame(GRAPH, 300)
    batch = {key: torch.from_numpy(value).unsqueeze(0) for key, value in item.items()}
    without_relations = {
        key: torch.zeros_like(value)
        if key in {"oracle_scene_edges", "oracle_task_edges", "oracle_grounding"}
        else value
        for key, value in batch.items()
    }
    for use_relations in (False, True):
        torch.manual_seed(17)
        encoder = TypedNodeGraphEncoder(
            output_dim=128, hidden_size=64, use_relations=use_relations
        )
        encoder.graph_gate.data.fill_(1.0)
        aligned = encoder(batch)
        removed = encoder(without_relations)
        if use_relations:
            assert not torch.allclose(aligned, removed)
        else:
            torch.testing.assert_close(aligned, removed)


VARIATIONS = (
    "symbolic_relational",
    "relative_relational",
    "relative_event",
    "temporal_delta",
    "active_frontier",
    "dual_stream_gated",
    "robust_relational",
    "hierarchical_multiscale",
)


def _variation_batch(frame: int = 300, previous_frame: int = 295):
    current = load_oracle_graph_frame(GRAPH, frame)
    previous = load_oracle_graph_frame(GRAPH, previous_frame)
    batch = {key: torch.from_numpy(value).unsqueeze(0) for key, value in current.items()}
    batch.update({
        key.replace("oracle_", "oracle_prev_", 1): torch.from_numpy(value).unsqueeze(0)
        for key, value in previous.items()
    })
    return batch


def test_graph_variations_use_purpose_specific_token_budgets():
    batch = _variation_batch()
    expected = {
        "symbolic_relational": 17,
        "relative_relational": 17,
        "relative_event": 12,
        "temporal_delta": 34,
        "active_frontier": 14,
        "dual_stream_gated": 12,
        "robust_relational": 8,
        "hierarchical_multiscale": 25,
    }
    for name, budget in expected.items():
        encoder = build_oracle_graph_encoder(variant=name, output_dim=128, hidden_size=64)
        tokens, mask = _encode_graph_tokens_and_mask(encoder, batch)
        assert encoder.num_graph_tokens == budget
        assert tokens.shape == (1, budget, 128)
        assert mask.shape == (1, budget)
        assert mask.any()
        assert torch.isfinite(tokens).all()
    frontier = build_oracle_graph_encoder(
        variant="active_frontier", output_dim=128, hidden_size=64
    )
    assert frontier.token_mask(batch).sum() <= 14


def test_symbolic_relational_is_invariant_to_pose():
    batch = _variation_batch()
    moved = {key: value.clone() for key, value in batch.items()}
    moved["oracle_scene_features"][..., 2:9] += 100.0
    torch.manual_seed(17)
    encoder = GraphVariationEncoder("symbolic_relational", output_dim=64, hidden_size=64)
    encoder.graph_gate.data.fill_(1.0)
    torch.testing.assert_close(encoder(batch), encoder(moved))


def test_temporal_delta_responds_to_previous_graph():
    batch = _variation_batch()
    same = {key: value.clone() for key, value in batch.items()}
    for key in list(batch):
        if key.startswith("oracle_prev_"):
            current_key = key.replace("oracle_prev_", "oracle_", 1)
            same[key] = batch[current_key].clone()
    torch.manual_seed(17)
    encoder = GraphVariationEncoder("temporal_delta", output_dim=64, hidden_size=64)
    encoder.graph_gate.data.fill_(1.0)
    assert not torch.allclose(encoder(batch), encoder(same))


def test_temporal_inference_fills_filtered_previous_graph_and_advances_history():
    batch = _variation_batch()
    current = {
        key: value for key, value in batch.items() if not key.startswith("oracle_prev_")
    }
    encoder = GraphVariationEncoder("temporal_delta", output_dim=64, hidden_size=64)
    first, first_history = _prepare_graph_inputs(encoder, current, torch.device("cpu"))
    assert first_history is not None
    for key, value in current.items():
        previous_key = key.replace("oracle_", "oracle_prev_", 1)
        torch.testing.assert_close(first[previous_key], value)

    changed = {key: value.clone() for key, value in current.items()}
    changed["oracle_scene_features"][..., 2] += 1.0
    second, second_history = _prepare_graph_inputs(
        encoder, changed, torch.device("cpu"), first_history
    )
    torch.testing.assert_close(
        second["oracle_prev_scene_features"], current["oracle_scene_features"]
    )
    torch.testing.assert_close(
        second_history["oracle_scene_features"], changed["oracle_scene_features"]
    )


def test_robust_relational_is_deterministic_only_in_eval_mode():
    batch = _variation_batch()
    torch.manual_seed(17)
    encoder = GraphVariationEncoder(
        "robust_relational", output_dim=64, hidden_size=64, dropout_probability=0.5
    )
    encoder.graph_gate.data.fill_(1.0)
    encoder.eval()
    torch.testing.assert_close(encoder(batch), encoder(batch))
    encoder.train()
    assert not torch.allclose(encoder(batch), encoder(batch))
def test_relative_graph_is_invariant_to_global_translation():
    batch = _variation_batch()
    moved = {key: value.clone() for key, value in batch.items()}
    for key in ("oracle_scene_features", "oracle_prev_scene_features"):
        moved[key][..., 2:5] += torch.tensor([10.0, -7.0, 3.0])
    torch.manual_seed(17)
    encoder = GraphVariationEncoder("relative_event", output_dim=64, hidden_size=64)
    encoder.graph_gate.data.fill_(1.0)
    encoder.eval()
    torch.testing.assert_close(encoder(batch), encoder(moved), rtol=1e-5, atol=1e-5)


def test_relative_event_responds_to_previous_graph():
    batch = _variation_batch()
    same = {key: value.clone() for key, value in batch.items()}
    for key in list(batch):
        if key.startswith("oracle_prev_"):
            same[key] = batch[key.replace("oracle_prev_", "oracle_", 1)].clone()
    torch.manual_seed(17)
    encoder = GraphVariationEncoder("relative_event", output_dim=64, hidden_size=64)
    encoder.graph_gate.data.fill_(1.0)
    assert not torch.allclose(encoder(batch), encoder(same))


def test_residual_fusion_starts_as_exact_identity_and_receives_gradient():
    torch.manual_seed(17)
    fusion = GraphResidualFusion(feature_dim=64, num_heads=8)
    features = torch.randn(2, 7, 64)
    graph = torch.randn(2, 12, 64)
    feature_mask = torch.ones(2, 7, dtype=torch.bool)
    graph_mask = torch.ones(2, 12, dtype=torch.bool)
    fused = fusion(features, feature_mask, graph, graph_mask)
    torch.testing.assert_close(fused, features)
    fused.sum().backward()
    assert fusion.cross_attention.out_proj.weight.grad is not None
    assert torch.count_nonzero(fusion.cross_attention.out_proj.weight.grad) > 0
