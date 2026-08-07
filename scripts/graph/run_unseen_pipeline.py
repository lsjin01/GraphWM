"""Run the instruction-first unseen task-scene graph pipeline end to end."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def build_commands(args, episode_dir: Path):
    python = str(Path(sys.executable))
    cache = episode_dir / "01_observation_cache.json"
    bootstrap = episode_dir / "02_bootstrap_scene.json"
    generated_task = episode_dir / "03_llm_task_graph.json"
    fused = episode_dir / "04_fused_task_scene.json"
    world = episode_dir / "05_world_state.json"
    quality = episode_dir / "06_quality.json"
    combined = episode_dir / "combined_scene_task.png"
    timeline = episode_dir / "world_state_timeline.png"

    cache_command = [
        python, str(ROOT / "scripts/data/cache_grounded_sam2_episode.py"),
        "--video-root", str(args.video_root),
        "--output", str(cache),
        "--episode", str(args.episode),
        "--anchor-frame", str(args.anchor_frame),
        "--device", args.device,
        "--query-mode", getattr(args, "query_mode", "descriptive"),
        "--semantic-verifier", getattr(
            args, "semantic_verifier", "openai/clip-vit-base-patch32"
        ),
    ]
    if getattr(args, "no_semantic_verifier", False):
        cache_command.append("--no-semantic-verifier")
    if getattr(args, "actions_npz", None):
        cache_command += ["--actions-npz", str(args.actions_npz)]
    if getattr(args, "proprio_npz", None):
        cache_command += ["--proprio-npz", str(args.proprio_npz)]
    if args.task_graph:
        cache_command += ["--task-graph", str(args.task_graph)]
    else:
        cache_command += ["--instruction", args.instruction]

    commands = [("observation_cache", cache_command, cache)]
    task_path = args.task_graph
    if not task_path:
        commands.append((
            "bootstrap_scene",
            [
                python, str(ROOT / "scripts/graph/fuse_task_scene_episode.py"),
                "--cache", str(cache), "--output", str(bootstrap),
            ],
            bootstrap,
        ))
        commands.append((
            "llm_task_graph",
            [
                python, str(ROOT / "scripts/graph/qwen_task_decompose.py"),
                "--joint-json", str(bootstrap),
                "--output", str(generated_task),
                "--model", args.llm_model,
            ],
            generated_task,
        ))
        task_path = generated_task

    commands.extend([
        (
            "fused_task_scene",
            [
                python, str(ROOT / "scripts/graph/fuse_task_scene_episode.py"),
                "--cache", str(cache), "--task-graph", str(task_path),
                "--output", str(fused),
            ],
            fused,
        ),
        (
            "world_state",
            [
                python, str(ROOT / "scripts/graph/infer_task_world_state.py"),
                "--input", str(fused), "--output", str(world),
            ],
            world,
        ),
        (
            "quality",
            [
                python, str(ROOT / "scripts/eval/evaluate_pipeline_quality.py"),
                "--input", str(world), "--output", str(quality),
            ],
            quality,
        ),
    ])
    if not args.skip_visualization:
        commands.extend([
            (
                "combined_visualization",
                [
                    python, str(ROOT / "viz/render_combined_scene_task.py"),
                    "--input", str(world), "--output", str(combined),
                    "--frame", str(args.anchor_frame),
                ],
                combined,
            ),
            (
                "world_state_timeline",
                [
                    python, str(ROOT / "viz/render_world_state_timeline.py"),
                    "--input", str(world), "--output", str(timeline),
                ],
                timeline,
            ),
        ])
    return commands


def write_manifest(path: Path, manifest: dict):
    path.write_text(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--episode", type=int, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--task-graph", type=Path)
    source.add_argument("--instruction")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--anchor-frame", type=int, default=200)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--query-mode", choices=("bare", "descriptive"), default="descriptive"
    )
    parser.add_argument(
        "--semantic-verifier", default="openai/clip-vit-base-patch32"
    )
    parser.add_argument("--no-semantic-verifier", action="store_true")
    parser.add_argument("--llm-model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--actions-npz", type=Path)
    parser.add_argument("--proprio-npz", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-visualization", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    episode_dir = args.output_root / f"episode_{args.episode:06d}"
    episode_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = episode_dir / "pipeline_manifest.json"
    commands = build_commands(args, episode_dir)
    manifest = {
        "format": "graph_world_model.unseen_pipeline.v1",
        "episode": args.episode,
        "mode": "provided_task_graph" if args.task_graph else "instruction_first",
        "status": "dry_run" if args.dry_run else "running",
        "simulator_identifiers_used_as_input": False,
        "stages": [],
    }
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment.setdefault(
        "MPLCONFIGDIR", str(episode_dir / ".matplotlib")
    )
    Path(environment["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    for name, command, artifact in commands:
        stage = {
            "name": name,
            "artifact": str(artifact),
            "command": command,
        }
        if args.dry_run:
            stage["status"] = "planned"
        elif args.resume and artifact.exists():
            stage["status"] = "reused"
        else:
            stage["status"] = "running"
            manifest["stages"].append(stage)
            write_manifest(manifest_path, manifest)
            try:
                subprocess.run(command, cwd=ROOT, env=environment, check=True)
            except subprocess.CalledProcessError as error:
                stage["status"] = "failed"
                stage["returncode"] = error.returncode
                manifest["status"] = "failed"
                manifest["failed_stage"] = name
                write_manifest(manifest_path, manifest)
                raise
            stage["status"] = "completed"
        if stage not in manifest["stages"]:
            manifest["stages"].append(stage)

    manifest["status"] = "dry_run" if args.dry_run else "completed"
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    write_manifest(manifest_path, manifest)
    print(manifest_path)


if __name__ == "__main__":
    main()
