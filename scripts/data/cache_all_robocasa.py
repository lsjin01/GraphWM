#!/usr/bin/env python3
"""Cache all RoboCasa tasks as Observation + Scene-Task Graph -> next waypoint.

The adapter uses the dataset's human subtask boundaries as meaningful graph
waypoints.  It builds portable semantic nodes from episode metadata, rather
than depending on a task-specific simulator class or fixed entity ordering.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import tempfile

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn


CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
SCENE_TYPES = {"scene": 0, "agent": 1, "object": 2, "fixture": 3, "part": 4}
TASK_TYPES = {"instruction": 0, "activity": 1, "composite": 2, "atomic": 3, "primitive": 4}
REQUIRED = {"observation_tokens", "instruction_tokens", "scene_nodes", "scene_adj",
            "scene_types", "scene_mask", "task_static_nodes", "task_status", "task_adj",
            "task_types", "task_mask", "grounding", "target_index", "target_valid",
            "adapter_version"}
ADAPTER_VERSION = 3


def normalize(text: str) -> str:
    text = re.sub(r"[_\-/]+", " ", str(text).lower())
    return re.sub(r"\s+", " ", text).strip()


GROUNDING_STOPWORDS = {
    "a", "an", "the", "all", "other", "from", "in", "into", "on", "to", "of",
    "at", "by", "with", "and", "middle", "left", "right", "front", "back",
    "group", "area", "main", "room",
}


def semantic_tokens(text: str) -> set[str]:
    """Return order-independent entity tokens, with light plural/index cleanup."""
    result = set()
    for token in normalize(text).split():
        token = re.sub(r"\d+$", "", token)
        if token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("s") and not token.endswith("ss") and len(token) > 3:
            token = token[:-1]
        if token and token not in GROUNDING_STOPWORDS:
            result.add(token)
    return result


def valid_cache(path: Path, require_current: bool = True) -> bool:
    try:
        with np.load(path) as x:
            required = REQUIRED if require_current else REQUIRED - {"adapter_version"}
            return (required.issubset(x.files)
                    and x["observation_tokens"].shape[0] > 0
                    and x["instruction_tokens"].ndim == 2
                    and (not require_current or int(x["adapter_version"]) == ADAPTER_VERSION))
    except (OSError, ValueError, EOFError):
        return False


def atomic_save(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".npz", dir=path.parent)
    os.close(fd); temporary = Path(temporary)
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class FrozenEncoders:
    def __init__(self, device: torch.device, load_visual: bool = True):
        from torchvision.models import resnet18
        from transformers import CLIPTextModelWithProjection, CLIPTokenizerFast
        self.visual = None
        if load_visual:
            visual = resnet18(weights=None)
            visual.load_state_dict(torch.load(
                "/home/ubuntu/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth",
                map_location="cpu", weights_only=True))
            visual.fc = nn.Identity()
            self.visual = visual.eval().to(device)
        name = "openai/clip-vit-base-patch32"
        self.tokenizer = CLIPTokenizerFast.from_pretrained(name, local_files_only=True)
        self.text = CLIPTextModelWithProjection.from_pretrained(
            name, local_files_only=True).eval().to(device)
        self.device = device

    @torch.inference_mode()
    def texts(self, values: list[str]) -> np.ndarray:
        inputs = self.tokenizer(values, padding=True, truncation=True, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        return self.text(**inputs).text_embeds.float().cpu().numpy()

    @torch.inference_mode()
    def images(self, images: list[np.ndarray], batch_size: int) -> np.ndarray:
        if self.visual is None:
            raise RuntimeError("visual encoder was disabled for graph-only caching")
        output = []
        mean = torch.tensor([.485, .456, .406], device=self.device)[None, :, None, None]
        std = torch.tensor([.229, .224, .225], device=self.device)[None, :, None, None]
        for start in range(0, len(images), batch_size):
            x = torch.from_numpy(np.stack(images[start:start + batch_size])).to(self.device)
            x = x.permute(0, 3, 1, 2).float() / 255.0
            x = torch.nn.functional.interpolate(x, (224, 224), mode="bilinear", align_corners=False)
            output.append(self.visual((x - mean) / std).half().cpu().numpy())
        return np.concatenate(output)


def mapping(dataset: Path) -> dict[int, str]:
    return {row["task_index"]: row["task"] for row in (
        json.loads(line) for line in (dataset / "meta/tasks.jsonl").read_text().splitlines())}


def task_stages(table, labels: dict[int, str]) -> list[dict]:
    result, previous = [], None
    columns = ("annotation.human.subtask", "annotation.human.subtask_name",
               "annotation.human.subtask_stage", "subtask_idx")
    if not all(name in table.column_names for name in columns):
        # Human300 only publishes episode-level task annotations. Preserve an
        # honest static hierarchical task graph instead of fabricating temporal
        # subtask boundaries.
        phrase_key = "annotation.human.task_description"
        name_key = "annotation.human.task_name"
        phrase = labels[int(table[phrase_key][0].as_py())]
        atomic = labels[int(table[name_key][0].as_py())]
        return [{"frame": 0, "phrase": phrase, "atomic": atomic,
                 "stage": "active", "index": 0}]
    for frame in range(len(table)):
        values = tuple(int(table[name][frame].as_py()) for name in columns)
        if values == previous:
            continue
        result.append({"frame": frame, "phrase": labels[values[0]],
                       "atomic": labels[values[1]], "stage": labels[values[2]],
                       "index": values[3]})
        previous = values
    return result


ACTION_VERBS = {
    "add", "adjust", "arrange", "bring", "close", "cut", "fill", "get", "grab",
    "insert", "load", "move", "navigate", "open", "pick", "place", "pour",
    "press", "put", "remove", "rinse", "serve", "set", "start", "store",
    "take", "transfer", "turn", "wash",
}

FIXTURE_CANONICAL = {
    "cab": "cabinet", "singlecabinet": "cabinet", "hingecabinet": "cabinet",
    "opencabinet": "cabinet", "stovetop": "stove", "coffeemachine": "coffee machine",
    "toasteroven": "toaster oven", "standmixer": "stand mixer",
}


def canonical_fixture(value: str) -> str:
    value = normalize(value)
    if value in FIXTURE_CANONICAL:
        return FIXTURE_CANONICAL[value]
    for token, label in (
        ("fridge", "fridge"), ("cabinet", "cabinet"), ("drawer", "drawer"),
        ("stove", "stove"), ("sink", "sink"), ("microwave", "microwave"),
        ("dishwasher", "dishwasher"), ("counter", "counter"),
    ):
        if token in value:
            return label
    return value


def instruction_primitives(text: str) -> list[str]:
    """Conservatively expose a Human300 instruction's latent task hierarchy.

    Human300 provides episode-level language but no temporal subtask boundary.
    We therefore split only explicit discourse boundaries and verb-led
    conjunctions.  These clauses are hierarchy nodes, not fabricated temporal
    waypoints or future labels.
    """
    text = re.sub(r"\s+", " ", str(text)).strip(" .")
    chunks = re.split(
        r"\s*(?:[.;]\s*|\bthen\b|\bafter that\b|\bnext\b)\s*", text,
        flags=re.IGNORECASE,
    )
    result: list[str] = []
    verb_pattern = "|".join(sorted(ACTION_VERBS))
    for chunk in chunks:
        # Split "pick the mug and place it..." but preserve "forks and spoons".
        parts = re.split(
            rf"(?:\s*,\s*|\s+\band\b\s+)(?=(?:{verb_pattern})\b)",
            chunk, flags=re.IGNORECASE,
        )
        result.extend(part.strip(" ,.") for part in parts if part.strip(" ,."))
    return result or [text]


def _aliases(config: dict) -> list[str]:
    """Collect portable semantic aliases without simulator-local indices."""
    info = config.get("info", {})
    values = [config.get("name"), info.get("cat"), config.get("obj_groups")]
    values += list(info.get("groups", []))
    values += list(info.get("groups_containing_sampled_obj", []))
    result = []
    for value in values:
        if isinstance(value, (list, tuple)):
            candidates = value
        else:
            candidates = [value]
        for candidate in candidates:
            candidate = normalize(candidate or "")
            if candidate and candidate not in result and candidate not in {"all", "receptacle"}:
                result.append(candidate)
    return result


def _mentioned(alias: str, text: str, text_tokens: set[str]) -> bool:
    alias = normalize(alias)
    if not alias:
        return False
    if re.search(rf"\b{re.escape(alias)}s?\b", text):
        return True
    tokens = semantic_tokens(alias)
    # A one-word semantic category such as kettle or mug is reliable.  For
    # multi-word metadata aliases require all content tokens, preventing a
    # generic "plastic" or "main" match from selecting unrelated instances.
    return bool(tokens) and (
        (len(tokens) == 1 and next(iter(tokens)) in text_tokens)
        or (len(tokens) > 1 and tokens.issubset(text_tokens))
    )


def _is_distractor(config: dict) -> bool:
    name = normalize(config.get("name", ""))
    return any(marker in name for marker in (
        "distr", "dstr", "decoy", "decor", "extra", "clutter",
    ))


PART_PARENT_HINTS = {
    "burner": {"stove", "stovetop", "cooktop", "range"},
    "knob": {"stove", "stovetop", "cooktop", "range", "oven"},
    "button": {"coffee", "machine", "microwave", "kettle", "toaster", "dishwasher"},
    "spout": {"coffee", "machine", "kettle", "faucet"},
    "faucet": {"sink"},
    "basin": {"sink"},
    "rack": {"dishwasher", "oven", "fridge"},
    "shelf": {"cabinet", "fridge", "shelf"},
    "door": {"cabinet", "fridge", "microwave", "oven", "dishwasher"},
    "handle": {"cabinet", "fridge", "microwave", "oven", "dishwasher"},
}


def relevant_scene(meta: dict, phrases: list[str], max_nodes: int) -> list[dict]:
    """Select task-relevant persistent entities for the Human graph adapter.

    `fixture_refs` is the authoritative role-to-instance map supplied by
    RoboCasa.  Object configs explicitly marked as distractors are excluded,
    and placement fixtures are retained only for selected task objects.  This
    avoids the former KettleBoiling failure where one pan and eight counters
    entered the graph despite not being task targets.
    """
    nodes = [{"id": "scene/kitchen", "kind": "scene", "label": "kitchen", "level": 0},
             {"id": "agent/robot", "kind": "agent", "label": "robot", "level": 1}]
    all_text = normalize(" ".join(phrases))
    text_tokens = semantic_tokens(all_text)

    selected_objects = []
    fallback_objects = []
    for config in meta.get("object_cfgs", []):
        aliases = _aliases(config)
        label = normalize(config.get("info", {}).get("cat")
                          or config.get("obj_groups") or config["name"])
        entry = {"id": f"object/{config['name']}", "kind": "object", "label": label,
                 "aliases": aliases or [normalize(config["name"]), label], "level": 1,
                 "priority": 3}
        if _is_distractor(config):
            continue
        fallback_objects.append((config, entry))
        if any(_mentioned(alias, all_text, text_tokens) for alias in entry["aliases"]):
            selected_objects.append((config, entry))
    # Some atomic annotations use pronouns or generic "object". Do not produce
    # an empty scene graph in that case; retain non-distractor task objects.
    if not selected_objects:
        selected_objects = fallback_objects
    nodes.extend(entry for _, entry in selected_objects)

    fixtures = meta.get("fixtures", {})
    seen: set[str] = set()
    fixture_nodes = []
    for alias, reference in meta.get("fixture_refs", {}).items():
        if reference in seen:
            # Preserve additional semantic roles on an already selected fixture.
            node = next(x for x in fixture_nodes if x["reference"] == reference)
            node["aliases"] = list(dict.fromkeys(node["aliases"] + [normalize(alias)]))
            continue
        seen.add(reference)
        cls = fixtures.get(reference, {}).get("cls", alias)
        role = normalize(alias)
        label = canonical_fixture(cls if role in {
            "src fixture", "target fixture", "fixture", "receptacle",
        } else alias if alias else cls)
        fixture_nodes.append({
            "id": f"fixture/{reference}", "kind": "fixture", "label": label,
            "aliases": list(dict.fromkeys(
                [normalize(alias), normalize(cls), canonical_fixture(cls),
                 normalize(reference)])),
            "level": 1, "reference": reference, "priority": 4,
        })
    # Initial support/receptacle matters, but only for objects retained above.
    for config, _ in selected_objects:
        reference = config.get("placement", {}).get("fixture")
        if not isinstance(reference, str) or reference in seen:
            continue
        seen.add(reference); cls = fixtures.get(reference, {}).get("cls", reference)
        fixture_nodes.append({
            "id": f"fixture/{reference}", "kind": "fixture",
            "label": canonical_fixture(cls),
            "aliases": [normalize(cls), canonical_fixture(cls), normalize(reference)], "level": 1,
            "reference": reference, "priority": 2,
        })
    # Some RoboCasa tasks omit fixture_refs even though the fixture is present in
    # the simulator metadata.  Recover only fixtures named by the instruction or
    # human subtasks, preserving the observation-portable semantic contract.
    for reference, fixture in fixtures.items():
        if reference in seen:
            continue
        cls = canonical_fixture(fixture.get("cls", reference))
        aliases = [normalize(fixture.get("cls", reference)), cls, normalize(reference)]
        mentioned = any(_mentioned(alias, all_text, text_tokens) for alias in aliases)
        represented = any(
            semantic_tokens(alias) & semantic_tokens(" ".join(node["aliases"]))
            for alias in aliases for node in fixture_nodes
        )
        if mentioned and not represented:
            seen.add(reference)
            fixture_nodes.append({
                "id": f"fixture/{reference}", "kind": "fixture", "label": cls,
                "aliases": aliases, "level": 1, "reference": reference, "priority": 1,
            })
    nodes.extend(fixture_nodes)

    for part in ("door", "button", "handle", "burner", "rack", "shelf",
                 "faucet", "spout", "basin", "knob"):
        if part in all_text:
            hints = PART_PARENT_HINTS.get(part, set())
            candidates = [node for node in fixture_nodes
                          if semantic_tokens(" ".join(node["aliases"])) & hints]
            if not candidates:
                candidates = fixture_nodes
            parent = max(candidates, key=lambda x: x.get("priority", 0), default=None)
            if parent is not None:
                nodes.append({"id": f"part/{parent['id'].split('/',1)[1]}/{part}", "kind": "part",
                              "label": part, "aliases": [part], "level": 2,
                              "parent": parent["id"], "priority": 5})
    if len(nodes) > max_nodes:
        # Retain entities mentioned by the instruction/subtasks before distractors.
        ranked = sorted(nodes[2:], key=lambda node: (
            any(_mentioned(a, all_text, text_tokens) for a in node.get("aliases", [])),
            node.get("priority", 0),
        ), reverse=True)
        nodes = nodes[:2] + ranked[:max_nodes - 2]
    return nodes


def grounded_nodes(phrase: str, nodes: list[dict]) -> list[int]:
    phrase = normalize(phrase)
    phrase_tokens = semantic_tokens(phrase)
    exact_result, fuzzy_scores = [], []
    for index, node in enumerate(nodes):
        if node["kind"] in ("scene", "agent"):
            continue
        aliases = node.get("aliases", [node["label"]])
        exact = any(alias and re.search(rf"\b{re.escape(alias)}s?\b", phrase)
                    for alias in aliases)
        # Metadata names often reverse noun/modifier order (bottle_plastic vs.
        # "plastic bottle"). Require two shared content tokens for fuzzy matches
        # to avoid grounding generic one-word coincidences to distractors.
        overlap = max((len(semantic_tokens(alias) & phrase_tokens) for alias in aliases),
                      default=0)
        if exact:
            exact_result.append(index)
        if overlap >= 2:
            fuzzy_scores.append((overlap, index))
    if exact_result:
        candidates = exact_result
    elif fuzzy_scores:
        best = max(score for score, _ in fuzzy_scores)
        candidates = [index for score, index in fuzzy_scores if score == best]
    else:
        return []
    # Multiple instances are valid only when the language explicitly asks for
    # a collection. Otherwise retain the most task-specific instance per
    # semantic label. This prevents "counter" from grounding every counter in
    # a kitchen while preserving tasks such as "move all bowls".
    plural = bool(re.search(
        r"\b(all|both|each|every|two|three|four|multiple|several)\b", phrase))
    # Detect a plural only for a candidate entity label; unrelated words such
    # as "this" must not cause every same-label fixture to be grounded.
    for index in candidates:
        noun = normalize(nodes[index]["label"]).split()[-1]
        plural_form = noun[:-1] + "ies" if noun.endswith("y") else noun + "s"
        plural = plural or bool(re.search(rf"\b{re.escape(plural_form)}\b", phrase))
    if plural:
        return candidates
    by_label: dict[str, int] = {}
    for index in candidates:
        label = nodes[index]["label"]
        previous = by_label.get(label)
        if previous is None or nodes[index].get("priority", 0) > nodes[previous].get("priority", 0):
            by_label[label] = index
    return list(by_label.values())


def grounded_primitives(primitives: list[str], nodes: list[dict]) -> list[list[int]]:
    """Ground a primitive sequence with lightweight object coreference."""
    result, recent_objects = [], []
    for primitive in primitives:
        indices = grounded_nodes(primitive, nodes)
        objects = [i for i in indices if nodes[i]["kind"] == "object"]
        if objects:
            recent_objects = objects
        elif (re.search(r"\b(it|them|this|these|that|those)\b", normalize(primitive))
              or re.search(r"\b(release|drop)\b", normalize(primitive))):
            indices = list(dict.fromkeys(recent_objects + indices))
        result.append(indices)
    return result


def graphs(nodes: list[dict], stages: list[dict], semantic: np.ndarray,
           max_nodes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count, actual = len(stages), len(nodes)
    features = np.zeros((count, max_nodes, 521), np.float16)
    features[:, :actual, :512] = semantic[None].astype(np.float16)
    types = np.zeros(max_nodes, np.int64); mask = np.zeros(max_nodes, bool); mask[:actual] = True
    base = np.zeros((max_nodes, max_nodes), bool); np.fill_diagonal(base, True)
    index = {node["id"]: i for i, node in enumerate(nodes)}
    for i, node in enumerate(nodes):
        types[i] = SCENE_TYPES[node["kind"]]
        features[:, i, 512] = node["level"] / 2.0
        if node["level"] == 1: base[0, i] = True
        if "parent" in node: base[index[node["parent"]], i] = True
    adjacency = np.repeat(base[None], count, axis=0)
    robot = 1
    held = None
    for stage_index, current in enumerate(stages):
        # Effects from earlier completed primitives define the current graph.
        for completed in stages[:stage_index]:
            phrase = normalize(completed["phrase"]); grounded = grounded_nodes(phrase, nodes)
            objects = [i for i in grounded if nodes[i]["kind"] == "object"]
            fixtures = [i for i in grounded if nodes[i]["kind"] in ("fixture", "part")]
            if any(word in phrase for word in ("pick", "grasp", "take")) and objects:
                held = objects[0]; adjacency[stage_index, robot, held] = True
                features[stage_index, held, 514] = 1
            if any(word in phrase for word in ("place", "put", "insert", "load")) and objects:
                obj = objects[0]
                adjacency[stage_index, robot, obj] = False; held = None
                if fixtures: adjacency[stage_index, fixtures[-1], obj] = True
                elif len(objects) > 1: adjacency[stage_index, objects[-1], obj] = True
                features[stage_index, obj, 515] = 1
            for entity in grounded:
                if "open" in phrase: features[stage_index, entity, 516] = 1
                if "close" in phrase: features[stage_index, entity, 517] = 1
                if any(x in phrase for x in ("turn on", "start", "press")): features[stage_index, entity, 518] = 1
                features[stage_index, entity, 520] = 1
            if "navigate" in phrase and grounded:
                adjacency[stage_index, robot, grounded[-1]] = True
                features[stage_index, grounded[-1], 519] = 1
        active = grounded_nodes(current["phrase"], nodes)
        features[stage_index, active, 513] = 1
    return features, adjacency, types, mask


def task_graph(stages: list[dict], instruction: str, encoder: FrozenEncoders,
               scene_nodes: list[dict], max_nodes: int):
    meaningful = [s for s in stages if normalize(s["stage"]) != "done"]
    if len(meaningful) == 1:
        clauses = instruction_primitives(meaningful[0]["phrase"])
        if len(clauses) > 1:
            source = meaningful[0]
            meaningful = [
                {**source, "phrase": clause, "hierarchy_only": True}
                for clause in clauses
            ]
    atomic_labels = list(dict.fromkeys(normalize(s["atomic"]) for s in meaningful))
    nodes = [("instruction", instruction, 0), ("activity", "kitchen manipulation", 1),
             ("composite", instruction, 2)]
    nodes += [("atomic", label, 3) for label in atomic_labels]
    nodes += [("primitive", s["phrase"], 4) for s in meaningful]
    if len(nodes) > max_nodes:
        raise ValueError(f"task graph requires {len(nodes)} nodes, max={max_nodes}")
    actual, count = len(nodes), len(stages)
    text = encoder.texts([node[1] for node in nodes])
    static = np.zeros((max_nodes, 513), np.float16); static[:actual, :512] = text.astype(np.float16)
    types = np.zeros(max_nodes, np.int64); mask = np.zeros(max_nodes, bool); mask[:actual] = True
    adjacency = np.zeros((max_nodes, max_nodes), bool); np.fill_diagonal(adjacency, True)
    for i, (kind, _, level) in enumerate(nodes):
        types[i] = TASK_TYPES[kind]; static[i, 512] = level / 4.0
    adjacency[0, 1] = True; adjacency[1, 2] = True
    atomic_offset, primitive_offset = 3, 3 + len(atomic_labels)
    for j, stage in enumerate(meaningful):
        atomic = atomic_labels.index(normalize(stage["atomic"]))
        adjacency[2, atomic_offset + atomic] = True
        adjacency[atomic_offset + atomic, primitive_offset + j] = True
        if j: adjacency[primitive_offset + j - 1, primitive_offset + j] = True
    status = np.zeros((count, max_nodes, 4), np.float16)
    grounding = np.zeros((count, max_nodes, max_nodes), bool)
    primitive_grounding = grounded_primitives(
        [stage["phrase"] for stage in meaningful], scene_nodes)
    for s in range(count):
        # Without published boundaries Human300 has one real waypoint.  Mark
        # its first decomposed clause active, leaving the rest pending; do not
        # pretend that clause indices are observed time.
        done = min(s, len(meaningful))
        for j in range(len(meaningful)):
            status[s, primitive_offset + j, 2 if j < done else (1 if j == done else 0)] = 1
        for a, label in enumerate(atomic_labels):
            members = [j for j, x in enumerate(meaningful) if normalize(x["atomic"]) == label]
            state = 2 if members and all(j < done for j in members) else (1 if done in members else 0)
            status[s, atomic_offset + a, state] = 1
        top_state = 2 if done == len(meaningful) else 1
        status[s, :3, top_state] = 1
        if s < len(meaningful):
            primitive = primitive_offset + s
            atomic = atomic_offset + atomic_labels.index(normalize(meaningful[s]["atomic"]))
            for scene_index in primitive_grounding[s]:
                grounding[s, scene_index, primitive] = True
                grounding[s, scene_index, atomic] = True
    return static, status, adjacency, types, mask, grounding


def video_frames(dataset: Path, episode: int, indices: list[int], encoder: FrozenEncoders,
                 batch_size: int) -> np.ndarray:
    camera_features = []
    for camera in CAMERAS:
        matches = list((dataset / "videos").rglob(f"observation.images.{camera}/episode_{episode:06d}.mp4"))
        if len(matches) != 1:
            raise FileNotFoundError(f"episode video {camera}/{episode}: {matches}")
        capture = cv2.VideoCapture(str(matches[0])); images = []
        for frame in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, bgr = capture.read()
            if not ok: raise RuntimeError(f"failed to decode {matches[0]} frame {frame}")
            images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        capture.release(); camera_features.append(encoder.images(images, batch_size))
    return np.stack(camera_features, axis=1)


def cache_episode(task: str, dataset: Path, episode: int, output: Path,
                  encoder: FrozenEncoders, args) -> None:
    cache_exists = valid_cache(output, require_current=not args.refresh_graphs)
    if not args.overwrite and not args.refresh_graphs and cache_exists:
        return
    if args.refresh_graphs and not cache_exists:
        raise FileNotFoundError(f"graph refresh requires an existing valid cache: {output}")
    parquet = next((dataset / "data").rglob(f"episode_{episode:06d}.parquet"))
    schema_names = set(pq.read_schema(parquet).names)
    preferred = ["annotation.human.subtask", "annotation.human.subtask_name",
                 "annotation.human.subtask_stage", "subtask_idx"]
    if all(name in schema_names for name in preferred):
        columns = preferred + ["observation.state"]
    else:
        columns = ["annotation.human.task_description", "annotation.human.task_name",
                   "observation.state"]
    table = pq.read_table(parquet, columns=columns)
    labels = mapping(dataset); stages = task_stages(table, labels)
    if len(stages) < 1: return
    instruction = json.loads((dataset / "meta/episodes.jsonl").read_text().splitlines()[episode])["tasks"][0]
    meta = json.loads((dataset / "extras" / f"episode_{episode:06d}" / "ep_meta.json").read_text())
    scene_nodes = relevant_scene(meta, [instruction] + [s["phrase"] for s in stages], args.max_scene_nodes)
    scene_semantic = encoder.texts([node["label"] for node in scene_nodes])
    scene, scene_adj, scene_types, scene_mask = graphs(
        scene_nodes, stages, scene_semantic, args.max_scene_nodes)
    task_static, task_status, task_adj, task_types, task_mask, grounding = task_graph(
        stages, instruction, encoder, scene_nodes, args.max_task_nodes)
    if args.refresh_graphs:
        with np.load(output) as cached:
            observation = cached["observation_tokens"].copy()
            instruction_tokens = cached["instruction_tokens"].copy()
        if observation.shape[0] != len(stages):
            raise ValueError(f"cached/source waypoint mismatch: {observation.shape[0]} != {len(stages)}")
    elif args.graph_only:
        # Current-graph VLA consumes scene/task tensors, not cached image
        # features.  Keep the established tensor contract with a highly
        # compressible placeholder and read RGB directly during VLA training.
        observation = np.zeros((len(stages), len(CAMERAS) + 1, 512), np.float16)
        instruction_tokens = encoder.texts([instruction]).astype(np.float16)
    else:
        visual = video_frames(dataset, episode, [s["frame"] for s in stages], encoder,
                              args.batch_size)
        proprio = np.asarray(table["observation.state"].to_pylist(), np.float32)[
            [s["frame"] for s in stages]]
        proprio_token = np.zeros((len(stages), 1, 512), np.float16)
        proprio_token[:, 0, :proprio.shape[1]] = proprio.astype(np.float16)
        observation = np.concatenate((visual, proprio_token), axis=1)
        instruction_tokens = encoder.texts([instruction]).astype(np.float16)
    target = np.minimum(np.arange(len(stages)) + 1, len(stages) - 1)
    valid = np.arange(len(stages)) < len(stages) - 1
    atomic_save(output, observation_tokens=observation,
                instruction_tokens=instruction_tokens,
                scene_nodes=scene, scene_adj=scene_adj, scene_types=scene_types,
                scene_mask=scene_mask, task_static_nodes=task_static, task_status=task_status,
                task_adj=task_adj, task_types=task_types, task_mask=task_mask,
                grounding=grounding, target_index=target, target_valid=valid,
                task_name=np.asarray(task), scene_labels=np.asarray([n["label"] for n in scene_nodes]),
                scene_ids=np.asarray([n["id"] for n in scene_nodes]),
                adapter_version=np.asarray(ADAPTER_VERSION, dtype=np.int64))


def discover(root: Path):
    result = []
    # Supports both a direct task root and the official
    # pretrain/{atomic,composite}/Task/date/lerobot hierarchy.
    datasets = sorted(path for path in root.rglob("lerobot")
                      if (path / "data").is_dir() and (path / "meta").is_dir())
    for dataset in datasets:
        task_dir = dataset.parent.parent
        for parquet in sorted((dataset / "data").rglob("episode_*.parquet")):
            result.append((task_dir.name, dataset, int(parquet.stem.rsplit("_", 1)[1])))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-scene-nodes", type=int, default=32)
    parser.add_argument("--max-task-nodes", type=int, default=32)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--tasks", nargs="+", help="optional task directory names to cache")
    parser.add_argument("--tasks-file", type=Path,
                        help="newline-delimited task names (safer for large task sets)")
    parser.add_argument("--overwrite", action="store_true", help="replace otherwise valid caches")
    parser.add_argument("--refresh-graphs", action="store_true",
                        help="rebuild graph fields while reusing cached observation tokens")
    parser.add_argument("--graph-only", action="store_true",
                        help="skip RGB decoding/encoding; cache only graph and text tensors")
    args = parser.parse_args()
    items = discover(args.data_root)
    if args.tasks or args.tasks_file:
        selected = set(args.tasks or [])
        if args.tasks_file:
            selected.update(args.tasks_file.read_text().splitlines())
        items = [item for item in items if item[0] in selected]
        missing = selected - {item[0] for item in items}
        if missing:
            raise ValueError(f"unknown or empty tasks: {sorted(missing)}")
    items = [item for i, item in enumerate(items) if i % args.num_shards == args.shard_index]
    if args.limit is not None: items = items[:args.limit]
    encoder = FrozenEncoders(torch.device(args.device), load_visual=not args.graph_only)
    for index, (task, dataset, episode) in enumerate(items, 1):
        output = args.output_root / task / f"episode_{episode:06d}.npz"
        try:
            cache_episode(task, dataset, episode, output, encoder, args)
            print(f"[{index}/{len(items)}] {task}/episode_{episode:06d}", flush=True)
        except Exception as error:
            print(f"ERROR {task}/episode_{episode:06d}: {error}", flush=True)
            raise


if __name__ == "__main__":
    main()
