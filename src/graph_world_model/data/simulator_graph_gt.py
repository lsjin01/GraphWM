"""Convert lossless RoboCasa simulator replay into hierarchical graph GT."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


TASK_NODES = [
    {"id": "task/instruction", "kind": "instruction", "level": 0},
    {"id": "task/activity/brewing", "kind": "activity", "label": "brewing", "level": 1},
    {
        "id": "task/composite/prepare_coffee",
        "kind": "composite",
        "label": "prepare coffee",
        "level": 2,
    },
    {"id": "task/atomic/setup_mug", "kind": "atomic", "label": "setup mug", "level": 3},
    {
        "id": "task/atomic/start_machine",
        "kind": "atomic",
        "label": "start machine",
        "level": 3,
    },
    {
        "id": "task/primitive/acquire_mug",
        "kind": "primitive",
        "label": "locate, reach and grasp mug",
        "level": 4,
    },
    {
        "id": "task/primitive/transport_mug",
        "kind": "primitive",
        "label": "transport mug to coffee machine",
        "level": 4,
    },
    {
        "id": "task/primitive/align_release_mug",
        "kind": "primitive",
        "label": "align and release mug under dispenser",
        "level": 4,
    },
    {
        "id": "task/primitive/press_button",
        "kind": "primitive",
        "label": "reach and press start button",
        "level": 4,
    },
]

TASK_EDGES = [
    ["task/instruction", "task/activity/brewing", "decomposes_to"],
    ["task/activity/brewing", "task/composite/prepare_coffee", "decomposes_to"],
    ["task/composite/prepare_coffee", "task/atomic/setup_mug", "decomposes_to"],
    ["task/composite/prepare_coffee", "task/atomic/start_machine", "decomposes_to"],
    ["task/atomic/setup_mug", "task/primitive/acquire_mug", "decomposes_to"],
    ["task/atomic/setup_mug", "task/primitive/transport_mug", "decomposes_to"],
    ["task/atomic/setup_mug", "task/primitive/align_release_mug", "decomposes_to"],
    ["task/atomic/start_machine", "task/primitive/press_button", "decomposes_to"],
    ["task/primitive/acquire_mug", "task/primitive/transport_mug", "precedes"],
    ["task/primitive/transport_mug", "task/primitive/align_release_mug", "precedes"],
    ["task/primitive/align_release_mug", "task/primitive/press_button", "precedes"],
]


def _load(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _sustained_first(values: list[bool], width: int = 3) -> int | None:
    run = 0
    for index, value in enumerate(values):
        run = run + 1 if value else 0
        if run >= width:
            return index - width + 1
    return None


def _sustained_release(values: list[bool], after: int, width: int = 3) -> int | None:
    return_value = _sustained_first([not value for value in values[after:]], width)
    return None if return_value is None else after + return_value


def _relevant_contact(snapshot: dict, left: str, right: str) -> bool:
    for geom_a, geom_b in snapshot["contacts"]:
        pair = (geom_a.lower(), geom_b.lower())
        if any(left in a and right in b for a, b in (pair, pair[::-1])):
            return True
    return False


def _task_boundaries(snapshots: list[dict]) -> dict[str, int]:
    holding = [
        _relevant_contact(snapshot, "gripper", "obj_g") for snapshot in snapshots
    ]
    under = [bool(snapshot["predicates"].get("mug_under_dispenser")) for snapshot in snapshots]
    machine_on = [bool(snapshot["predicates"].get("machine_on")) for snapshot in snapshots]
    success = [bool(snapshot["predicates"].get("success")) for snapshot in snapshots]
    near_machine = []
    for snapshot in snapshots:
        mug = np.asarray(snapshot["objects"]["obj"]["position"], dtype=float)
        machine = np.asarray(snapshot["fixtures"]["coffee_machine"]["position"], dtype=float)
        near_machine.append(bool(np.linalg.norm(mug - machine) < 0.28))
    last = len(snapshots) - 1
    grasp = _sustained_first(holding) or 0
    near = _sustained_first(near_machine[grasp:])
    near = last if near is None else grasp + near
    under_start = _sustained_first(under)
    under_start = last if under_start is None else under_start
    # A few contact-free frames occur while the object is still being aligned.
    # Require a stable release after placement before advancing the task graph.
    release = _sustained_release(holding, under_start, width=10)
    release = under_start if release is None else max(under_start, release)
    on = _sustained_first(machine_on)
    on = last if on is None else on
    terminal = _sustained_first(success)
    terminal = last if terminal is None else terminal
    return {
        "grasp": grasp,
        "near_machine": near,
        "under_dispenser": under_start,
        "release": release,
        "machine_on": on,
        "terminal_success": terminal,
    }


def _active_primitive(frame: int, boundaries: dict[str, int]) -> str | None:
    if frame >= boundaries["terminal_success"]:
        return None
    if frame < boundaries["grasp"]:
        return "task/primitive/acquire_mug"
    if frame < boundaries["near_machine"]:
        return "task/primitive/transport_mug"
    if frame < boundaries["release"]:
        return "task/primitive/align_release_mug"
    return "task/primitive/press_button"


def _status(active: str | None, primitive: str) -> str:
    order = [
        "task/primitive/acquire_mug",
        "task/primitive/transport_mug",
        "task/primitive/align_release_mug",
        "task/primitive/press_button",
    ]
    if active is None:
        return "completed"
    return "completed" if order.index(primitive) < order.index(active) else (
        "active" if primitive == active else "pending"
    )


def build_preparecoffee_graph_gt(
    raw_path: Path, dataset: Path, output: Path
) -> dict:
    raw = _load(raw_path)
    episode = int(raw["episode"])
    episode_dir = dataset / "extras" / f"episode_{episode:06d}"
    meta = json.loads((episode_dir / "ep_meta.json").read_text(encoding="utf-8"))
    parquet_path = dataset / "data" / "chunk-000" / f"episode_{episode:06d}.parquet"
    table = pq.read_table(parquet_path, columns=["action", "timestamp"])
    actions = table["action"].to_pylist()
    timestamps = table["timestamp"].to_pylist()
    snapshots = raw["snapshots"]
    if not (len(snapshots) == len(actions) == len(timestamps)):
        raise ValueError(
            f"unaligned episode {episode}: states={len(snapshots)}, actions={len(actions)}"
        )

    object_configs = {config["name"]: config for config in meta["object_cfgs"]}
    scene_nodes = [
        {"id": "scene/kitchen", "kind": "scene", "label": "kitchen", "level": 0},
        {"id": "entity/robot", "kind": "agent", "label": "robot", "level": 1},
        {"id": "entity/mug", "kind": "object", "label": "mug", "level": 1},
        {
            "id": "entity/distractor",
            "kind": "object",
            "label": object_configs["distr_cab"]["info"]["cat"],
            "level": 1,
        },
        {"id": "fixture/cabinet", "kind": "fixture", "label": "cabinet", "level": 1},
        {
            "id": "fixture/coffee_machine",
            "kind": "fixture",
            "label": "coffee machine",
            "level": 1,
        },
        {
            "id": "part/coffee_machine/dispenser",
            "kind": "part",
            "label": "dispenser",
            "level": 2,
        },
        {
            "id": "part/coffee_machine/start_button",
            "kind": "part",
            "label": "start button",
            "level": 2,
        },
    ]
    static_scene_edges = [
        ["scene/kitchen", node["id"], "contains"]
        for node in scene_nodes
        if node["level"] == 1
    ] + [
        ["fixture/coffee_machine", "part/coffee_machine/dispenser", "has_part"],
        ["fixture/coffee_machine", "part/coffee_machine/start_button", "has_part"],
    ]
    groundings = [
        ["task/primitive/acquire_mug", "entity/mug", "grounds_to"],
        ["task/primitive/transport_mug", "entity/mug", "grounds_to"],
        ["task/primitive/transport_mug", "fixture/coffee_machine", "grounds_to"],
        ["task/primitive/align_release_mug", "entity/mug", "grounds_to"],
        [
            "task/primitive/align_release_mug",
            "part/coffee_machine/dispenser",
            "grounds_to",
        ],
        [
            "task/primitive/press_button",
            "part/coffee_machine/start_button",
            "grounds_to",
        ],
    ]
    boundaries = _task_boundaries(snapshots)
    primitives = [node["id"] for node in TASK_NODES if node["kind"] == "primitive"]
    frames = []
    previous_edges: set[tuple[str, str, str]] = set()
    previous_active = None
    for index, snapshot in enumerate(snapshots):
        active = _active_primitive(index, boundaries)
        dynamic_edges: set[tuple[str, str, str]] = set()
        holding = _relevant_contact(snapshot, "gripper", "obj_g")
        in_cabinet = _relevant_contact(snapshot, "cab", "obj_g")
        under = bool(snapshot["predicates"].get("mug_under_dispenser"))
        if holding:
            dynamic_edges.add(("entity/robot", "entity/mug", "holds"))
        elif under:
            dynamic_edges.add(
                ("part/coffee_machine/dispenser", "entity/mug", "aligned_under")
            )
            dynamic_edges.add(("fixture/coffee_machine", "entity/mug", "temporally_contains"))
        elif in_cabinet:
            dynamic_edges.add(("fixture/cabinet", "entity/mug", "temporally_contains"))
        if _relevant_contact(snapshot, "cab", "distr_cab"):
            dynamic_edges.add(
                ("fixture/cabinet", "entity/distractor", "temporally_contains")
            )
        added = sorted(dynamic_edges - previous_edges)
        removed = sorted(previous_edges - dynamic_edges)
        frames.append(
            {
                "frame": int(snapshot["frame"]),
                "timestamp": float(timestamps[index]),
                "action": [float(value) for value in actions[index]],
                "node_state": {
                    "entity/mug": snapshot["objects"]["obj"],
                    "entity/distractor": snapshot["objects"]["distr_cab"],
                    "fixture/cabinet": snapshot["fixtures"]["cab"],
                    "fixture/coffee_machine": snapshot["fixtures"]["coffee_machine"],
                },
                "dynamic_edges": [list(edge) for edge in sorted(dynamic_edges)],
                "edge_delta": {
                    "added": [list(edge) for edge in added],
                    "removed": [list(edge) for edge in removed],
                },
                "active_task": active,
                "task_states": {primitive: _status(active, primitive) for primitive in primitives},
                "task_delta": (
                    {"from": previous_active, "to": active}
                    if active != previous_active
                    else None
                ),
                "predicates": snapshot["predicates"],
            }
        )
        previous_edges = dynamic_edges
        previous_active = active

    task_nodes = [dict(node) for node in TASK_NODES]
    task_nodes[0]["label"] = raw["instruction"]
    result = {
        "schema_version": 1,
        "format": "graph_world_model.hierarchical_scene_task_gt",
        "task": "PrepareCoffee",
        "episode": episode,
        "instruction": raw["instruction"],
        "alignment": {
            "frame_stride": 1,
            "frames": len(frames),
            "rgb_source": "original RoboCasa LeRobot camera videos",
            "privileged_simulator_data": "teacher_and_evaluation_only",
        },
        "scene_graph": {"nodes": scene_nodes, "static_edges": static_scene_edges},
        "task_graph": {"nodes": task_nodes, "edges": TASK_EDGES},
        "task_scene_grounding": groundings,
        "event_boundaries": boundaries,
        "frames": frames,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output, "wt", encoding="utf-8", compresslevel=6) as handle:
        json.dump(result, handle, separators=(",", ":"))
    return result


KETTLE_TASK_NODES = [
    {"id": "task/instruction", "kind": "instruction", "level": 0},
    {"id": "task/activity/brewing", "kind": "activity", "label": "brewing", "level": 1},
    {
        "id": "task/composite/kettle_boiling",
        "kind": "composite",
        "label": "kettle boiling",
        "level": 2,
    },
    {
        "id": "task/atomic/place_kettle",
        "kind": "atomic",
        "label": "place kettle on burner",
        "level": 3,
    },
    {
        "id": "task/atomic/activate_burner",
        "kind": "atomic",
        "label": "activate kettle burner",
        "level": 3,
    },
    {
        "id": "task/primitive/acquire_kettle",
        "kind": "primitive",
        "label": "locate, reach and grasp kettle",
        "level": 4,
    },
    {
        "id": "task/primitive/transport_kettle",
        "kind": "primitive",
        "label": "transport kettle to stove",
        "level": 4,
    },
    {
        "id": "task/primitive/place_kettle_on_burner",
        "kind": "primitive",
        "label": "align and release kettle on burner",
        "level": 4,
    },
    {
        "id": "task/primitive/turn_on_burner",
        "kind": "primitive",
        "label": "turn on the kettle burner",
        "level": 4,
    },
]

KETTLE_TASK_EDGES = [
    ["task/instruction", "task/activity/brewing", "decomposes_to"],
    ["task/activity/brewing", "task/composite/kettle_boiling", "decomposes_to"],
    ["task/composite/kettle_boiling", "task/atomic/place_kettle", "decomposes_to"],
    ["task/composite/kettle_boiling", "task/atomic/activate_burner", "decomposes_to"],
    ["task/atomic/place_kettle", "task/primitive/acquire_kettle", "decomposes_to"],
    ["task/atomic/place_kettle", "task/primitive/transport_kettle", "decomposes_to"],
    ["task/atomic/place_kettle", "task/primitive/place_kettle_on_burner", "decomposes_to"],
    ["task/atomic/activate_burner", "task/primitive/turn_on_burner", "decomposes_to"],
    ["task/primitive/acquire_kettle", "task/primitive/transport_kettle", "precedes"],
    ["task/primitive/transport_kettle", "task/primitive/place_kettle_on_burner", "precedes"],
    ["task/primitive/place_kettle_on_burner", "task/primitive/turn_on_burner", "precedes"],
]

KETTLE_PRIMITIVES = [
    "task/primitive/acquire_kettle",
    "task/primitive/transport_kettle",
    "task/primitive/place_kettle_on_burner",
    "task/primitive/turn_on_burner",
]


def _kettle_task_boundaries(snapshots: list[dict]) -> dict[str, int]:
    holding = [_relevant_contact(item, "gripper", "obj_g") for item in snapshots]
    on_burner = [bool(item["predicates"].get("kettle_on_burner")) for item in snapshots]
    burner_on = [bool(item["predicates"].get("kettle_burner_on")) for item in snapshots]
    success = [bool(item["predicates"].get("success")) for item in snapshots]
    near_stove = []
    for item in snapshots:
        kettle = np.asarray(item["objects"]["obj"]["position"], dtype=float)
        stove = np.asarray(item["fixtures"]["stove"]["position"], dtype=float)
        # 0.55 m marks 10% of episodes as already near at the grasp frame,
        # eliminating the transport primitive. Across all 501 demonstrations,
        # 0.48 m is crossed after grasp and before burner placement in every case.
        near_stove.append(bool(np.linalg.norm(kettle[:2] - stove[:2]) < 0.48))
    end = len(snapshots)
    grasp = _sustained_first(holding)
    grasp = end - 1 if grasp is None else grasp
    near = _sustained_first(near_stove[grasp:])
    near = end - 1 if near is None else grasp + near
    placed = _sustained_first(on_burner)
    placed = end - 1 if placed is None else placed
    # Do not treat the first transient burner contact as a completed placement.
    # Advance only after the kettle has remained released on the burner.
    release = _sustained_release(holding, placed, width=10)
    release = placed if release is None else max(placed, release)
    on = _sustained_first(burner_on)
    on = end - 1 if on is None else on
    terminal = _sustained_first(success)
    terminal = end if terminal is None else terminal
    return {
        "grasp": grasp,
        "near_stove": near,
        "on_burner": placed,
        "release": release,
        "burner_on": on,
        "terminal_success": terminal,
    }


def _kettle_active_primitive(frame: int, boundaries: dict[str, int]) -> str | None:
    if frame >= boundaries["terminal_success"]:
        return None
    if frame < boundaries["grasp"]:
        return "task/primitive/acquire_kettle"
    if frame < boundaries["near_stove"]:
        return "task/primitive/transport_kettle"
    if frame < boundaries["release"]:
        return "task/primitive/place_kettle_on_burner"
    return "task/primitive/turn_on_burner"


def _ordered_status(active: str | None, primitive: str, order: list[str]) -> str:
    if active is None:
        return "completed"
    if order.index(primitive) < order.index(active):
        return "completed"
    return "active" if primitive == active else "pending"


def build_kettleboiling_graph_gt(raw_path: Path, dataset: Path, output: Path) -> dict:
    raw = _load(raw_path)
    episode = int(raw["episode"])
    episode_dir = dataset / "extras" / f"episode_{episode:06d}"
    meta = json.loads((episode_dir / "ep_meta.json").read_text(encoding="utf-8"))
    parquet_path = dataset / "data" / "chunk-000" / f"episode_{episode:06d}.parquet"
    table = pq.read_table(parquet_path, columns=["action", "timestamp"])
    actions = table["action"].to_pylist()
    timestamps = table["timestamp"].to_pylist()
    snapshots = raw["snapshots"]
    if not (len(snapshots) == len(actions) == len(timestamps)):
        raise ValueError(
            f"unaligned episode {episode}: states={len(snapshots)}, actions={len(actions)}"
        )

    object_configs = {config["name"]: config for config in meta["object_cfgs"]}
    scene_nodes = [
        {"id": "scene/kitchen", "kind": "scene", "label": "kitchen", "level": 0},
        {"id": "entity/robot", "kind": "agent", "label": "robot", "level": 1},
        {"id": "entity/kettle", "kind": "object", "label": "kettle", "level": 1},
        {
            "id": "entity/distractor",
            "kind": "object",
            "label": object_configs["stove_distr"]["info"]["cat"],
            "level": 1,
        },
        {"id": "fixture/counter", "kind": "fixture", "label": "counter", "level": 1},
        {"id": "fixture/stove", "kind": "fixture", "label": "stove", "level": 1},
        {"id": "part/stove/burner", "kind": "part", "label": "target burner", "level": 2},
        {"id": "part/stove/knob", "kind": "part", "label": "target burner knob", "level": 2},
    ]
    static_scene_edges = [
        ["scene/kitchen", node["id"], "contains"]
        for node in scene_nodes
        if node["level"] == 1
    ] + [
        ["fixture/stove", "part/stove/burner", "has_part"],
        ["fixture/stove", "part/stove/knob", "has_part"],
        ["part/stove/knob", "part/stove/burner", "controls"],
    ]
    groundings = [
        ["task/primitive/acquire_kettle", "entity/kettle", "grounds_to"],
        ["task/primitive/transport_kettle", "entity/kettle", "grounds_to"],
        ["task/primitive/transport_kettle", "fixture/stove", "grounds_to"],
        ["task/primitive/place_kettle_on_burner", "entity/kettle", "grounds_to"],
        ["task/primitive/place_kettle_on_burner", "part/stove/burner", "grounds_to"],
        ["task/primitive/turn_on_burner", "part/stove/knob", "grounds_to"],
        ["task/primitive/turn_on_burner", "part/stove/burner", "grounds_to"],
    ]
    boundaries = _kettle_task_boundaries(snapshots)
    frames = []
    previous_edges: set[tuple[str, str, str]] = set()
    previous_active = None
    for index, snapshot in enumerate(snapshots):
        active = _kettle_active_primitive(index, boundaries)
        predicates = snapshot["predicates"]
        dynamic_edges: set[tuple[str, str, str]] = set()
        holding = _relevant_contact(snapshot, "gripper", "obj_g")
        if holding:
            dynamic_edges.add(("entity/robot", "entity/kettle", "holds"))
        elif predicates.get("kettle_on_burner"):
            dynamic_edges.add(("part/stove/burner", "entity/kettle", "supports"))
        elif predicates.get("kettle_on_stove"):
            dynamic_edges.add(("fixture/stove", "entity/kettle", "supports"))
        elif predicates.get("kettle_on_counter"):
            dynamic_edges.add(("fixture/counter", "entity/kettle", "supports"))
        if predicates.get("kettle_burner_on"):
            dynamic_edges.add(("part/stove/knob", "part/stove/burner", "activates"))
        if predicates.get("distractor_on_stove"):
            dynamic_edges.add(("fixture/stove", "entity/distractor", "supports"))
        added = sorted(dynamic_edges - previous_edges)
        removed = sorted(previous_edges - dynamic_edges)
        frames.append(
            {
                "frame": int(snapshot["frame"]),
                "timestamp": float(timestamps[index]),
                "action": [float(value) for value in actions[index]],
                "node_state": {
                    "entity/kettle": snapshot["objects"]["obj"],
                    "entity/distractor": snapshot["objects"]["stove_distr"],
                    "fixture/counter": snapshot["fixtures"]["counter"],
                    "fixture/stove": snapshot["fixtures"]["stove"],
                    "part/stove/burner": {
                        "location": predicates.get("kettle_burner_location"),
                        "distance": predicates.get("kettle_burner_distance"),
                        "on": bool(predicates.get("kettle_burner_on")),
                    },
                },
                "dynamic_edges": [list(edge) for edge in sorted(dynamic_edges)],
                "edge_delta": {
                    "added": [list(edge) for edge in added],
                    "removed": [list(edge) for edge in removed],
                },
                "active_task": active,
                "task_states": {
                    primitive: _ordered_status(active, primitive, KETTLE_PRIMITIVES)
                    for primitive in KETTLE_PRIMITIVES
                },
                "task_delta": (
                    {"from": previous_active, "to": active}
                    if active != previous_active
                    else None
                ),
                "predicates": predicates,
            }
        )
        previous_edges = dynamic_edges
        previous_active = active

    task_nodes = [dict(node) for node in KETTLE_TASK_NODES]
    task_nodes[0]["label"] = raw["instruction"]
    result = {
        "schema_version": 1,
        "format": "graph_world_model.hierarchical_scene_task_gt",
        "task": "KettleBoiling",
        "episode": episode,
        "instruction": raw["instruction"],
        "alignment": {
            "frame_stride": 1,
            "frames": len(frames),
            "rgb_source": "original RoboCasa LeRobot camera videos",
            "privileged_simulator_data": "teacher_and_evaluation_only",
        },
        "scene_graph": {"nodes": scene_nodes, "static_edges": static_scene_edges},
        "task_graph": {"nodes": task_nodes, "edges": KETTLE_TASK_EDGES},
        "task_scene_grounding": groundings,
        "event_boundaries": boundaries,
        "frames": frames,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output, "wt", encoding="utf-8", compresslevel=6) as handle:
        json.dump(result, handle, separators=(",", ":"))
    return result
