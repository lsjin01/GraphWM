"""Constrained LLM extraction and verification of hierarchical robot task graphs."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable


DEFAULT_SKILLS = (
    "detect", "reach", "grasp", "transport", "align", "release",
    "press", "retract", "verify", "redetect", "recover",
)
DEFAULT_PREDICATES = (
    "visible", "reachable", "held_by", "near", "in", "on",
    "under_dispenser", "aligned", "released", "pressed", "clear",
)
LEVELS = {
    "instruction": 0,
    "activity": 1,
    "composite": 2,
    "atomic": 3,
    "phase": 4,
    "primitive": 5,
    "verification": 5,
    "recovery": 5,
}


class TaskGraphValidationError(ValueError):
    """Raised when an LLM response violates the executable task-graph contract."""


def _predicate_name(expression: str) -> str:
    return expression.split("(", 1)[0].strip()


def extract_json_object(text: str) -> dict:
    """Parse a JSON object from plain or fenced model output."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            raise TaskGraphValidationError("LLM output contains no JSON object")
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError as error:
            raise TaskGraphValidationError(f"invalid LLM JSON: {error}") from error
    if not isinstance(value, dict):
        raise TaskGraphValidationError("task graph must be a JSON object")
    return value


def validate_task_graph(
    graph: dict,
    scene_graph: dict,
    skills: tuple[str, ...] = DEFAULT_SKILLS,
    predicates: tuple[str, ...] = DEFAULT_PREDICATES,
) -> dict:
    """Strictly validate topology, vocabulary, grounding, and symbolic predicates."""
    if not isinstance(graph.get("nodes"), list) or not isinstance(graph.get("edges"), list):
        raise TaskGraphValidationError("nodes and edges must be lists")
    ids = [node.get("id") for node in graph["nodes"]]
    if any(not isinstance(node_id, str) or not node_id for node_id in ids):
        raise TaskGraphValidationError("every node requires a non-empty string id")
    if len(ids) != len(set(ids)):
        raise TaskGraphValidationError("node ids must be unique")

    by_id = {node["id"]: node for node in graph["nodes"]}
    scene_labels = set()
    for scene_node in scene_graph["nodes"]:
        if scene_node.get("kind") not in {"entity", "part", "state"}:
            continue
        scene_labels.add(scene_node["label"].lower())
        scene_labels.update(alias.lower() for alias in scene_node.get("aliases", []))
    errors = []
    for node in graph["nodes"]:
        kind = node.get("kind")
        if kind not in LEVELS:
            errors.append(f"{node['id']}: unsupported kind {kind}")
        if kind in {"primitive", "verification", "recovery"}:
            skill = node.get("skill")
            if skill not in skills:
                errors.append(f"{node['id']}: skill {skill!r} is not in robot API")
        for expression in [*node.get("preconditions", []), *node.get("effects", [])]:
            if _predicate_name(expression) not in predicates:
                errors.append(f"{node['id']}: predicate {expression!r} is not allowed")
        for label in node.get("grounding", []):
            if label.lower() not in scene_labels:
                errors.append(f"{node['id']}: scene grounding {label!r} is absent")

    parents = defaultdict(list)
    adjacency = defaultdict(list)
    for edge in graph["edges"]:
        source, target = edge.get("source"), edge.get("target")
        if source not in by_id or target not in by_id:
            errors.append(f"edge references missing node: {source} -> {target}")
            continue
        edge_type = edge.get("type")
        if edge_type == "decomposes_to":
            if LEVELS.get(by_id[source].get("kind"), -1) >= LEVELS.get(
                by_id[target].get("kind"), -1
            ):
                errors.append(f"hierarchy must descend: {source} -> {target}")
            parents[target].append(source)
        elif edge_type not in {"precedes", "on_failure"}:
            errors.append(f"unsupported edge type {edge_type!r}")
        adjacency[source].append(target)

    roots = [node for node in graph["nodes"] if node.get("kind") == "instruction"]
    if len(roots) != 1:
        errors.append("exactly one instruction root is required")
    for node in graph["nodes"]:
        if node.get("kind") != "instruction" and len(parents[node["id"]]) != 1:
            errors.append(f"{node['id']}: requires exactly one decomposition parent")

    visiting, visited = set(), set()

    def visit(node_id: str) -> None:
        if node_id in visiting:
            errors.append(f"cycle detected at {node_id}")
            return
        if node_id in visited:
            return
        visiting.add(node_id)
        for child in adjacency[node_id]:
            visit(child)
        visiting.remove(node_id)
        visited.add(node_id)

    for node_id in ids:
        visit(node_id)
    if errors:
        raise TaskGraphValidationError("; ".join(errors))

    graph["schema_version"] = 1
    graph["validation"] = {
        "valid": True,
        "checks": [
            "schema", "acyclic", "descending_hierarchy", "scene_grounding",
            "skill_vocabulary", "predicate_vocabulary",
        ],
    }
    return graph


def build_prompt(
    instruction: str,
    scene_graph: dict,
    skills: tuple[str, ...] = DEFAULT_SKILLS,
    predicates: tuple[str, ...] = DEFAULT_PREDICATES,
) -> str:
    """Create the constrained prompt used by either a local or remote LLM backend."""
    scene = [
        {"label": node["label"], "kind": node["kind"]}
        for node in scene_graph["nodes"]
        if node.get("kind") in {"entity", "part", "state"}
    ]
    return f"""You are a robot task-graph compiler.
Decompose recursively into:
instruction -> activity -> composite -> atomic -> phase -> primitive/verification/recovery.
Use only the provided scene labels, skills, and predicates. Return JSON only.
Every non-instruction node has exactly one decomposes_to parent. Add precedes edges
between ordered siblings and on_failure edges from verification to recovery.
Primitive leaves require a skill. Predicates use form name(arg1,arg2).

Instruction: {instruction}
Observed scene: {json.dumps(scene)}
Robot skills: {json.dumps(skills)}
Predicates: {json.dumps(predicates)}

Output: {{"nodes":[{{"id":"...", "kind":"...", "label":"...",
"skill":"optional", "grounding":[], "preconditions":[], "effects":[]}}],
"edges":[{{"type":"decomposes_to|precedes|on_failure",
"source":"...", "target":"..."}}]}}"""


def _bind_scene_nodes(graph: dict, scene_graph: dict) -> None:
    candidates = [
        node for node in scene_graph["nodes"]
        if node.get("kind") in {"entity", "part", "state"}
    ]
    label_to_id = {}
    for candidate in candidates:
        label_to_id[candidate["label"].lower()] = candidate["id"]
        for alias in candidate.get("aliases", []):
            label_to_id[alias.lower()] = candidate["id"]
    for node in graph["nodes"]:
        node["grounding_ids"] = [
            label_to_id[label.lower()]
            for label in node.get("grounding", [])
            if label.lower() in label_to_id
        ]


class HierarchicalTaskGraphExtractor:
    """Run a text LLM callback, then reject outputs outside the robot contract."""

    def __init__(
        self,
        generate: Callable[[str], str] | None = None,
        *,
        skills: tuple[str, ...] = DEFAULT_SKILLS,
        predicates: tuple[str, ...] = DEFAULT_PREDICATES,
        backend_name: str = "cached_llm_response",
    ) -> None:
        self.generate = generate
        self.skills = skills
        self.predicates = predicates
        self.backend_name = backend_name

    def extract(
        self,
        instruction: str,
        scene_graph: dict,
        *,
        cached_response: str | None = None,
        max_repair_attempts: int = 2,
    ) -> dict:
        prompt = build_prompt(instruction, scene_graph, self.skills, self.predicates)
        if cached_response is not None:
            response = cached_response
            backend = "cached_llm_response"
            attempts = 1
            graph = validate_task_graph(
                extract_json_object(response), scene_graph, self.skills, self.predicates
            )
        elif self.generate is not None:
            backend = self.backend_name
            repair_prompt = prompt
            for attempt in range(max_repair_attempts + 1):
                response = self.generate(repair_prompt)
                try:
                    graph = validate_task_graph(
                        extract_json_object(response),
                        scene_graph,
                        self.skills,
                        self.predicates,
                    )
                    attempts = attempt + 1
                    break
                except TaskGraphValidationError as error:
                    if attempt == max_repair_attempts:
                        raise
                    repair_prompt = (
                        prompt
                        + "\n\nYour previous JSON was rejected by the deterministic verifier:\n"
                        + str(error)
                        + "\nReturn a complete corrected JSON object only."
                    )
        else:
            raise ValueError("provide either an LLM generate callback or cached_response")
        _bind_scene_nodes(graph, scene_graph)
        graph["extraction"] = {
            "backend": backend,
            "attempts": attempts,
            "prompt": prompt,
            "response": response,
        }
        return graph
