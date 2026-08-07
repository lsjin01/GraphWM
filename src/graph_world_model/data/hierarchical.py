"""Hierarchical teacher/observed graph schema for sim-to-real training."""

from __future__ import annotations

import json
from pathlib import Path


PARTS_BY_FIXTURE = {
    "CoffeeMachine": ("dispenser", "start_button"),
    "HingeCabinet": ("left_door", "right_door", "handle"),
    "SingleCabinet": ("door", "handle"),
    "Microwave": ("door", "handle", "control_panel"),
    "Oven": ("door", "handle", "control_panel"),
    "Sink": ("basin", "faucet", "handle"),
    "Stove": ("burner", "knob"),
    "Toaster": ("slot", "lever", "button"),
}


def _relations_at(teacher: dict, frame: int) -> list[list[str | None]]:
    event = teacher["events"][0]
    for candidate in teacher["events"]:
        if candidate["t"] > frame:
            break
        event = candidate
    return event["relations"]


def _active_stage(teacher: dict, frame: int) -> dict:
    stages = teacher["task_graph"]["subtasks"]
    return next(
        (stage for stage in stages if stage["start"] <= frame <= stage["end"]),
        stages[-1],
    )


def build_observed_episode_graph(teacher: dict, frame: int) -> dict:
    """Convert an existing simulator teacher graph to a real-compatible schema.

    This adapter deliberately excludes simulator-only qpos/body IDs. The
    observation fields are marked ``teacher_proxy`` until a detector/tracker
    supplies them from RGB-D.
    """
    stage = _active_stage(teacher, frame)
    relations = _relations_at(teacher, frame)
    relevant = {"robot", *stage.get("args", [])}
    for relation, source, target in relations:
        if relation in {"held_by", "near", "in", "on", "under_dispenser", "pressing"}:
            relevant.add(source)
            if target is not None:
                relevant.add(target)

    nodes = [
        {
            "id": "kitchen",
            "kind": "room",
            "category": "kitchen",
            "observation": {"source": "persistent_map", "visible": True, "confidence": 1.0},
        },
        {
            "id": "robot",
            "kind": "robot",
            "category": "mobile_manipulator",
            "observation": {"source": "proprioception", "visible": True, "confidence": 1.0},
        },
        {
            "id": "robot/gripper",
            "kind": "robot_part",
            "category": "gripper",
            "observation": {"source": "proprioception", "visible": True, "confidence": 1.0},
        },
    ]
    edges = [
        {"type": "contains", "source": "kitchen", "target": "robot"},
        {"type": "has_part", "source": "robot", "target": "robot/gripper"},
    ]

    fixtures = teacher["scene"]["fixtures"]
    for fixture, metadata in fixtures.items():
        if fixture not in relevant:
            continue
        nodes.append(
            {
                "id": fixture,
                "kind": "fixture",
                "category": metadata["cls"],
                "observation": {
                    "source": "teacher_proxy",
                    "visible": True,
                    "confidence": 1.0,
                },
            }
        )
        edges.append({"type": "contains", "source": "kitchen", "target": fixture})
        for part in PARTS_BY_FIXTURE.get(metadata["cls"], ()):
            part_id = f"{fixture}/{part}"
            nodes.append(
                {
                    "id": part_id,
                    "kind": "fixture_part",
                    "category": part,
                    "observation": {
                        "source": "teacher_proxy",
                        "visible": True,
                        "confidence": 1.0,
                    },
                }
            )
            edges.append({"type": "has_part", "source": fixture, "target": part_id})

    for object_id, metadata in teacher["scene"]["objects"].items():
        if object_id not in relevant:
            continue
        nodes.append(
            {
                "id": object_id,
                "kind": "object",
                "category": metadata["cat"],
                "observation": {
                    "source": "teacher_proxy",
                    "visible": True,
                    "confidence": 1.0,
                },
            }
        )
        edges.append({"type": "contains", "source": "kitchen", "target": object_id})

    node_ids = {node["id"] for node in nodes}
    for relation, source, target in relations:
        if source in node_ids and (target is None or target in node_ids):
            edges.append({"type": relation, "source": source, "target": target})

    task_nodes, task_edges, grounding = [], [], []
    task = teacher["task_graph"]
    activity_id = f"activity/{task['activity']}"
    composite_id = f"task/{task['composite']}"
    task_nodes.extend(
        [
            {"id": activity_id, "kind": "activity", "status": "active"},
            {"id": composite_id, "kind": "composite", "status": "active"},
        ]
    )
    task_edges.append({"type": "decomposes_to", "source": activity_id, "target": composite_id})
    previous_step = None
    atomic_ids = {}
    atomic_spans = {}
    for item in task["subtasks"]:
        start, end = atomic_spans.get(item["atomic"], (item["start"], item["end"]))
        atomic_spans[item["atomic"]] = (min(start, item["start"]), max(end, item["end"]))
    for index, item in enumerate(task["subtasks"]):
        atomic_id = f"subtask/{item['atomic']}"
        if atomic_id not in atomic_ids:
            atomic_ids[atomic_id] = True
            atomic_start, atomic_end = atomic_spans[item["atomic"]]
            atomic_status = (
                "completed" if frame > atomic_end
                else "active" if frame >= atomic_start
                else "pending"
            )
            task_nodes.append(
                {"id": atomic_id, "kind": "subtask", "status": atomic_status}
            )
            task_edges.append(
                {"type": "decomposes_to", "source": composite_id, "target": atomic_id}
            )
        step_id = f"step/{index}:{item['stage']}"
        status = "completed" if frame > item["end"] else "active" if frame >= item["start"] else "pending"
        task_nodes.append({"id": step_id, "kind": "step", "status": status})
        task_edges.append({"type": "decomposes_to", "source": atomic_id, "target": step_id})
        if previous_step is not None:
            task_edges.append({"type": "precedes", "source": previous_step, "target": step_id})
        previous_step = step_id
        for argument in item.get("args", []):
            if argument in node_ids:
                grounding.append(
                    {
                        "type": "grounded_to",
                        "source": step_id,
                        "target": argument,
                        "active": status == "active",
                    }
                )

    return {
        "format_version": 2,
        "episode": teacher["episode"],
        "frame": frame,
        "instruction": task["lang"],
        "scene_graph": {"nodes": nodes, "edges": edges},
        "task_graph": {"nodes": task_nodes, "edges": task_edges},
        "grounding_edges": grounding,
        "observation_contract": {
            "deployment_inputs": ["multi_view_rgb_or_rgbd", "proprioception"],
            "teacher_only": ["mujoco_state", "contacts", "persistent_entity_ids"],
            "current_proxy_limit": "visibility/confidence are teacher_proxy, not detector output",
        },
    }


def convert_file(source: Path, output: Path, frame: int) -> dict:
    teacher = json.loads(source.read_text())
    graph = build_observed_episode_graph(teacher, frame)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(graph, indent=2))
    temporary.replace(output)
    return graph
