import numpy as np
import torch

from robocasa_graph.evaluation.rc365_eval.conventions import (
    dataset_action_to_env,
    env_action_to_dataset,
)
from robocasa_graph.legacy.graph_seer import ActionPolicy, future_mask
from robocasa_graph.legacy.behavior_cloning import masked_action_l1
from preprocess.robocasa365.sequence_dataset import experiment_splits
from robocasa_graph.settings import (
    OFFICIAL_COMPOSITE_SEEN_TASKS, OFFICIAL_COMPOSITE_UNSEEN_TASKS,
)
from robocasa_graph.evaluation.summarize_results import summarize, wilson


def test_action_layout_round_trip() -> None:
    action = np.arange(12, dtype=np.float32)
    restored = env_action_to_dataset(dataset_action_to_env(action))
    np.testing.assert_array_equal(restored, action)


def test_future_mask_excludes_padding_and_episode_tail() -> None:
    mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
    expected = torch.tensor([[True, True, False, False], [True, True, True, False]])
    torch.testing.assert_close(future_mask(mask, 1), expected)

def test_graph_seer_ablation_variants_keep_action_shape() -> None:
    batch, length, image_dim = 2, 3, 3 * 384
    x = torch.randn(batch, length, image_dim + 16)
    image = torch.randn(batch, length, image_dim)
    text = torch.randn(batch, length, 384)
    for variant in ("current", "future", "graph", "future+graph", "future+graph+sub"):
        model = ActionPolicy(variant, d=32)
        actions = model(x, image, image, text, text)
        assert actions.shape == (batch, length, 20, 12)
        assert torch.isfinite(actions).all()


def test_wilson_interval_contains_observed_rate() -> None:
    low, high = wilson(7, 10)
    assert low < 0.7 < high


def test_closed_loop_summary_is_paired_by_seed() -> None:
    def run(label, values):
        return {
            "label": label,
            "source": f"{label}.json",
            "policy": "graphseer",
            "policy_args": {"variant": label},
            "tasks": {"Task": {"horizon": 100, "trials": [
                {"seed": seed, "success": success}
                for seed, success in zip((10, 11, 12), values)
            ]}},
        }

    result = summarize([run("current", [False, True, False]),
                        run("graph", [True, True, False])])
    graph = result["runs"][1]
    assert graph["successes"] == 2
    assert graph["paired_vs_baseline"] == {"wins": 1, "losses": 0, "ties": 2}


def test_masked_action_l1_ignores_tail_padding() -> None:
    target = torch.zeros(1, 1, 3, 2)
    pred = torch.tensor([[[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]]])
    mask = torch.tensor([[[True, True, False]]])
    torch.testing.assert_close(masked_action_l1(pred, target, mask), torch.tensor(2.0))


def test_default_split_matches_official_composite_protocol() -> None:
    train, validation, seen_test, unseen = experiment_splits()
    assert {task for task, _ in train} == set(OFFICIAL_COMPOSITE_SEEN_TASKS)
    assert {task for task, _ in validation} == set(OFFICIAL_COMPOSITE_SEEN_TASKS)
    assert {task for task, _ in seen_test} == set(OFFICIAL_COMPOSITE_SEEN_TASKS)
    assert {task for task, _ in unseen} == set(OFFICIAL_COMPOSITE_UNSEEN_TASKS)
