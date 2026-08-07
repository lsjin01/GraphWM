import argparse
from pathlib import Path

import importlib.util


def _module():
    path = Path(__file__).parents[1] / "scripts" / "graph" / "run_unseen_pipeline.py"
    spec = importlib.util.spec_from_file_location("run_unseen_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


def test_instruction_first_pipeline_breaks_scene_task_cycle(tmp_path):
    args = argparse.Namespace(
        video_root=Path("/videos"),
        episode=3,
        task_graph=None,
        instruction="put the mug in the sink",
        anchor_frame=100,
        device="cuda",
        llm_model="local-llm",
        skip_visualization=False,
    )
    commands = _module().build_commands(args, tmp_path)
    names = [name for name, _, _ in commands]
    assert names[:4] == [
        "observation_cache", "bootstrap_scene",
        "llm_task_graph", "fused_task_scene",
    ]
    cache_command = commands[0][1]
    assert "--instruction" in cache_command
    assert "--task-graph" not in cache_command


def test_provided_task_graph_skips_bootstrap_llm(tmp_path):
    args = argparse.Namespace(
        video_root=Path("/videos"),
        episode=3,
        task_graph=Path("/task.json"),
        instruction=None,
        anchor_frame=100,
        device="cuda",
        llm_model="local-llm",
        skip_visualization=True,
    )
    commands = _module().build_commands(args, tmp_path)
    names = [name for name, _, _ in commands]
    assert "bootstrap_scene" not in names
    assert "llm_task_graph" not in names


def test_pipeline_forwards_real_compatible_control_streams(tmp_path):
    args = argparse.Namespace(
        video_root=Path("/videos"), episode=3, task_graph=Path("/task.json"),
        instruction=None, anchor_frame=100, device="cuda", llm_model="local",
        skip_visualization=True, actions_npz=Path("/actions.npz"),
        proprio_npz=Path("/proprio.npz"),
    )
    cache_command = _module().build_commands(args, tmp_path)[0][1]
    assert cache_command[cache_command.index("--actions-npz") + 1] == "/actions.npz"
    assert cache_command[cache_command.index("--proprio-npz") + 1] == "/proprio.npz"


def test_combined_visualization_uses_dynamic_world_task_state(tmp_path):
    args = argparse.Namespace(
        video_root=Path("/videos"), episode=3, task_graph=Path("/task.json"),
        instruction=None, anchor_frame=100, device="cuda", llm_model="local",
        skip_visualization=False,
    )
    commands = _module().build_commands(args, tmp_path)
    command = next(item for name, item, _ in commands if name == "combined_visualization")
    assert str(tmp_path / "05_world_state.json") in command
