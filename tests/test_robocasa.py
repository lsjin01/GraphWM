import os
from pathlib import Path

import pytest
import torch

from graph_world_model.data.robocasa import (
    CachedRoboCasaGraphTransitionDataset,
    RoboCasaGraphTransitionDataset,
    build_episode_cache,
)


DATA_ROOT = Path(os.environ.get("ROBOCASA_DATA_ROOT", "/nonexistent/robocasa365"))


@pytest.mark.skipif(not (DATA_ROOT / "features_v2").exists(), reason="RoboCasa365 unavailable")
def test_real_robocasa_transition():
    dataset = RoboCasaGraphTransitionDataset(DATA_ROOT, tasks=["ArrangeTea"], max_episodes=1)
    sample = dataset[0]
    assert sample["current"].node_features.shape == (1, 4, 32)
    assert sample["future"].adjacency.shape == (1, 4, 4)
    assert sample["action"].shape == (12,)


@pytest.mark.skipif(not (DATA_ROOT / "features_v2").exists(), reason="RoboCasa365 unavailable")
def test_cache_matches_online_adapter(tmp_path):
    task = "ArrangeTea"
    online = RoboCasaGraphTransitionDataset(DATA_ROOT, tasks=[task], max_episodes=1)
    _, feature, label, action = online.episodes[0]
    cache = build_episode_cache(task, feature, label, action)
    output = tmp_path / task / "episode_000000.pt"
    output.parent.mkdir()
    torch.save(cache, output)
    cached = CachedRoboCasaGraphTransitionDataset(tmp_path, tasks=[task])
    for key in ("node_features", "edge_features", "adjacency"):
        assert torch.equal(
            getattr(online[0]["current"], key),
            getattr(cached[0]["current"], key),
        )
    assert torch.equal(online[0]["action"], cached[0]["action"])
