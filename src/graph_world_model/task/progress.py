"""Infer hierarchical task progress from temporal world-state evidence."""

from __future__ import annotations

from collections import defaultdict
import re

from graph_world_model.perception.entity_fusion import concept


EXPRESSION = re.compile(r"([a-z_]+)\(([^)]*)\)")
LEAF_KINDS = {"primitive", "verification"}


def expression_key(expression: str) -> tuple[str, tuple[str, ...]] | None:
    match = EXPRESSION.fullmatch(expression.strip())
    if not match:
        return None
    return (
        match.group(1),
        tuple(concept(item.strip()) for item in match.group(2).split(",")),
    )


def add_temporal_task_progress(payload: dict) -> dict:
    task_graph = payload["task_graph"]
    nodes = task_graph.get("nodes", [])
    by_id = {node["id"]: node for node in nodes}
    children = defaultdict(list)
    for edge in task_graph.get("edges", []):
        if edge["type"] == "decomposes_to":
            children[edge["source"]].append(edge["target"])

    def leaf_descendants(identifier: str) -> set[str]:
        if by_id[identifier].get("kind") in LEAF_KINDS:
            return {identifier}
        result = set()
        for child in children[identifier]:
            result.update(leaf_descendants(child))
        return result

    leaves = [
        node["id"] for node in nodes if node.get("kind") in LEAF_KINDS
    ]
    prerequisites = defaultdict(set)
    for edge in task_graph.get("edges", []):
        if edge["type"] != "precedes":
            continue
        for target in leaf_descendants(edge["target"]):
            prerequisites[target].update(leaf_descendants(edge["source"]))

    completed: set[str] = set()
    achieved_effects: set[tuple[str, tuple[str, ...]]] = set()
    previous_statuses: dict[str, str] = {}
    activation_frame: dict[str, int] = {}
    saw_opening = False
    previous_gripper_phase = None
    action_aware = any(
        frame.get("control_state") for frame in payload.get("frames", [])
    )

    def effect_supported(
        key: tuple[str, tuple[str, ...]],
        world: dict,
        identifier: str,
        frame_index: int,
        control: dict,
        closing_after_opening: bool,
    ) -> bool:
        """Fuse symbolic effects with causal controller evidence.

        Projection-only predicates can become true long before an action starts
        (e.g. overlapping robot/object boxes).  When controller evidence exists,
        manipulation effects are therefore gated by the relevant action phase.
        """
        predicate, arguments = key
        truth = world.get(key, {}).get("truth") == "true"
        if not action_aware:
            return truth
        active_for = frame_index - activation_frame.get(identifier, frame_index)
        phase = control.get("gripper_phase")
        moving = control.get("arm_motion_norm", 0.0) >= .05
        if predicate == "reachable":
            return truth and phase == "opening" and moving
        if predicate == "held_by":
            return truth and saw_opening and (
                closing_after_opening or phase in {"closing", "holding"}
            )
        if predicate == "near":
            # A pre-existing 2-D proximity must not instantly finish transport.
            return truth and phase in {"closing", "holding"} and moving and active_for >= 12
        if predicate == "aligned":
            entailed = any(
                candidate_predicate == "under_dispenser"
                and candidate_arguments
                and arguments
                and candidate_arguments[0] == arguments[0]
                and state.get("truth") == "true"
                for (candidate_predicate, candidate_arguments), state in world.items()
            )
            return (truth or entailed) and moving and active_for >= 12
        if predicate == "released":
            return truth and phase == "opening" and active_for >= 1
        if predicate == "pressed":
            return truth and moving and active_for >= 2
        return truth

    for frame_index, frame in enumerate(payload.get("frames", [])):
        control = frame.get("control_state", {})
        gripper_phase = control.get("gripper_phase")
        closing_after_opening = (
            saw_opening
            and gripper_phase in {"closing", "holding"}
            and previous_gripper_phase == "opening"
        )
        if gripper_phase == "opening":
            saw_opening = True
        world = {
            (
                state["predicate"],
                tuple(concept(item) for item in state["arguments"]),
            ): state
            for state in frame.get("world_state", [])
        }

        # Completion is monotonic and requires every declared effect to have
        # positive evidence after ordering constraints are satisfied.
        changed = True
        completed_action_leaf = False
        while changed:
            changed = False
            for identifier in leaves:
                if identifier in completed or not prerequisites[identifier] <= completed:
                    continue
                activation_frame.setdefault(identifier, frame_index)
                effects = [
                    expression_key(item)
                    for item in by_id[identifier].get("effects", [])
                ]
                effects = [item for item in effects if item is not None]
                is_action_leaf = any(
                    key[0] not in {"visible"} for key in effects
                )
                if action_aware and completed_action_leaf and is_action_leaf:
                    continue
                if effects and all(
                    effect_supported(
                        key, world, identifier, frame_index, control,
                        closing_after_opening,
                    )
                    for key in effects
                ):
                    completed.add(identifier)
                    achieved_effects.update(effects)
                    completed_action_leaf = completed_action_leaf or is_action_leaf
                    changed = True

        leaf_status = {}
        active_assigned = False
        for identifier in leaves:
            node = by_id[identifier]
            if identifier in completed:
                leaf_status[identifier] = "completed"
                continue
            if not prerequisites[identifier] <= completed:
                leaf_status[identifier] = "pending"
                continue
            preconditions = [
                expression_key(item) for item in node.get("preconditions", [])
            ]
            preconditions = [item for item in preconditions if item is not None]
            values = [
                "true" if key in achieved_effects
                else world.get(key, {}).get("truth", "unknown")
                for key in preconditions
            ]
            if any(value == "false" for value in values):
                leaf_status[identifier] = "blocked"
            elif any(value == "unknown" for value in values):
                leaf_status[identifier] = "waiting_observation"
            elif not active_assigned:
                leaf_status[identifier] = "active"
                active_assigned = True
            else:
                leaf_status[identifier] = "ready"

        statuses = {}
        for node in reversed(nodes):
            identifier = node["id"]
            if node.get("kind") == "recovery":
                statuses[identifier] = "standby"
            elif identifier in leaf_status:
                statuses[identifier] = leaf_status[identifier]
            else:
                child_statuses = [
                    statuses[child] for child in children.get(identifier, [])
                    if by_id[child].get("kind") != "recovery"
                ]
                if child_statuses and all(
                    status == "completed" for status in child_statuses
                ):
                    statuses[identifier] = "completed"
                elif any(
                    status in {"active", "ready", "waiting_observation", "blocked"}
                    for status in child_statuses
                ):
                    statuses[identifier] = "active"
                else:
                    statuses[identifier] = "pending"

        frame["task_states"] = [
            {"id": node["id"], "status": statuses[node["id"]]}
            for node in nodes
        ]
        frame["task_delta"] = [
            {
                "id": identifier,
                "from": previous_statuses.get(identifier),
                "to": status,
            }
            for identifier, status in statuses.items()
            if previous_statuses.get(identifier) != status
        ]
        previous_statuses = statuses
        previous_gripper_phase = gripper_phase

    payload["task_progress_contract"] = {
        "completion": "monotonic after all effects become visually/control supported true",
        "ordering": "precedes constraints are inherited by descendant leaves",
        "unknown_policy": "unknown preconditions produce waiting_observation",
        "recovery_policy": "standby until an explicit failure detector activates recovery",
        "action_fusion": (
            "controller phase, arm motion, causal activation time, and visual "
            "effects jointly gate manipulation progress"
        ),
    }
    return payload
