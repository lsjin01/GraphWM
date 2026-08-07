"""Temporal state and delta construction for episode graphs."""

from __future__ import annotations


ENTITY_MAP = {
    "obj": "entity/cup/00",
    "robot": "entity/robot/00",
    "cab_1_left_group": "entity/cabinet/00",
    "coffee_machine_left_group": "entity/coffee_machine/00",
}
ENTITY_LABELS = {
    "entity/cup/00": "cup (task role: mug)",
    "entity/robot/00": "robot",
    "entity/cabinet/00": "cabinet",
    "entity/coffee_machine/00": "coffee machine",
}
PHASES = [
    ("Acquire mug", 0, 205),
    ("Position under dispenser", 206, 466),
    ("Activate machine", 467, 703),
    ("Done", 704, 744),
]


def relation_state(relations: list[list]) -> list[dict]:
    edges = []
    for relation, source, target in relations:
        source_id = ENTITY_MAP.get(source)
        target_id = ENTITY_MAP.get(target) if target else None
        if relation == "open" and source_id:
            edges.append({"type": "state:open", "source": source_id, "target": None})
        elif source_id and target_id:
            edges.append({"type": relation, "source": source_id, "target": target_id})
    return edges


def phase_at(frame: int) -> str:
    return next(label for label, start, end in PHASES if start <= frame <= end)


def build_timeline(teacher: dict, observation_frame: int = 300) -> dict:
    snapshots = []
    previous = set()
    for event in teacher["events"]:
        relations = relation_state(event["relations"])
        current = {(edge["type"], edge["source"], edge["target"]) for edge in relations}
        snapshots.append({
            "frame": event["t"],
            "persistent_nodes": [
                {"id": node_id, "label": label}
                for node_id, label in ENTITY_LABELS.items()
            ],
            "relations": relations,
            "delta": {
                "added": [list(value) for value in sorted(current - previous)],
                "removed": [list(value) for value in sorted(previous - current)],
            },
            "active_phase": phase_at(event["t"]),
            "observation_availability": (
                "open_vocab_keyframe" if event["t"] == observation_frame
                else "persistent_track_or_prediction_required"
            ),
        })
        previous = current
    return {
        "format_version": 1,
        "episode": teacher["episode"],
        "instruction": teacher["lang"],
        "temporal_model": {
            "node_policy": "persistent identity across time",
            "edge_policy": "timestamped relation state plus added/removed deltas",
            "observation_policy": "detector evidence is timestamped, never treated as persistent state",
        },
        "snapshots": snapshots,
    }
