from pathlib import Path

import torch
from torch import nn
from transformers.feature_extraction_utils import BatchFeature

from graph_world_model.groot_oracle_graph import (
    GR00TOracleGraphAdapter,
    OracleSceneTaskGraphEncoder,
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
