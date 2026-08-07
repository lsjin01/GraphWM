"""Conservative crop-level semantic verification for graph grounding."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from PIL import Image
from transformers import CLIPConfig, CLIPModel, CLIPProcessor


PROMPT_GROUPS = {
    "cup": {
        "cup": (
            "a close-up photo of a drinking mug with a handle",
            "a close-up photo of a ceramic coffee cup",
        ),
        "jar": (
            "a close-up photo of a jar or canister",
            "a close-up photo of a bottle",
        ),
        "appliance": ("a close-up photo of a kitchen appliance",),
        "robot": ("a close-up photo of a robot arm",),
        "other": ("a close-up photo of another kitchen object",),
    },
    "coffee machine": {
        "coffee machine": (
            "a photo of a coffee maker",
            "a photo of a single serve pod coffee machine",
            "a photo of an espresso coffee machine with a drip tray",
            "a photo of an automatic coffee brewing appliance",
        ),
        "toaster": (
            "a photo of a bread toaster",
            "a photo of a toaster oven",
        ),
        "mug": ("a photo of a drinking mug with a handle",),
        "other appliance": ("a photo of another kitchen countertop appliance",),
    },
    "dispenser": {
        "dispenser": (
            "a close-up photo of an espresso machine dispensing nozzle",
            "a close-up photo of a coffee outlet spout or brew head",
        ),
        "gauge": (
            "a close-up photo of a round pressure gauge or dial",
            "a close-up photo of an appliance display",
        ),
        "button": ("a close-up photo of an appliance push button",),
        "mug": ("a close-up photo of a drinking mug",),
        "robot": ("a close-up photo of a robot arm or gripper",),
        "other": ("a close-up photo of another machine part",),
    },
    "button": {
        "button": (
            "a close-up photo of a small appliance push button",
            "a close-up photo of a coffee machine control button",
        ),
        "gauge": ("a close-up photo of a round pressure gauge or dial",),
        "nozzle": ("a close-up photo of a coffee dispensing nozzle",),
        "robot": ("a close-up photo of a robot arm or gripper",),
        "other": ("a close-up photo of another machine part",),
    },
}
TEMPORAL_PART_LABELS = {"button", "dispenser", "knob", "handle"}
UNKNOWN_PROMPT_GROUPS = {
    "cup": (
        "a photo of a drinking mug with a handle",
        "a photo of a ceramic coffee cup",
    ),
    "coffee machine": (
        "a photo of a coffee maker",
        "a photo of a single serve pod coffee machine",
        "a photo of an espresso coffee machine with a drip tray",
    ),
    "jar": ("a photo of a jar or canister",),
    "toaster": ("a photo of a toaster",),
    "other": ("a photo of another kitchen object",),
}


def semantic_decision(label: str, probabilities: dict[str, float]) -> str:
    """Return verified, rejected or uncertain without forcing a closed set."""
    positive = probabilities.get(label, 0.0)
    best_label, best_score = max(
        probabilities.items(), key=lambda item: item[1]
    )
    if best_label == label and positive >= .35:
        return "verified"
    if positive < .15 and best_label != label and best_score >= .60:
        return "rejected"
    return "uncertain"


def unknown_resolution(probabilities: dict[str, float]) -> str | None:
    ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    best_label, best_score = ranked[0]
    margin = best_score - ranked[1][1]
    return best_label if (
        best_label in {"cup", "coffee machine"}
        and best_score >= .45 and margin >= .15
    ) else None


class ClipCropVerifier:
    """Batch CLIP verifier that never relabels detector observations."""

    def __init__(self, model_id: str, device: str = "cpu"):
        self.model_id = model_id
        self.device = device
        self.processor = CLIPProcessor.from_pretrained(
            model_id, local_files_only=True
        )
        try:
            self.model = CLIPModel.from_pretrained(
                model_id, local_files_only=True, use_safetensors=True
            )
        except OSError:
            # A cached ref may point to an older .bin snapshot while another
            # cached revision contains safe weights. Never fall back to
            # torch.load on versions affected by CVE-2025-32434.
            from huggingface_hub import scan_cache_dir

            safe_snapshots = [
                revision.snapshot_path
                for repository in scan_cache_dir().repos
                if repository.repo_id == model_id
                for revision in repository.revisions
                if any(
                    file.file_name == "model.safetensors"
                    for file in revision.files
                )
            ]
            if not safe_snapshots:
                raise
            config = CLIPConfig.from_pretrained(
                model_id, local_files_only=True
            )
            self.model = CLIPModel.from_pretrained(
                str(sorted(safe_snapshots)[-1]),
                config=config,
                local_files_only=True,
                use_safetensors=True,
            )
        self.model = self.model.to(device).eval()

    def verify(self, image, detections: Sequence[dict]) -> list[dict]:
        output = [dict(item) for item in detections]
        for label, groups in PROMPT_GROUPS.items():
            indices = [
                index for index, item in enumerate(output)
                if item["label"] == label
            ]
            if not indices:
                continue
            crops, valid_indices = [], []
            height, width = image.shape[:2]
            for index in indices:
                x1, y1, x2, y2 = output[index]["bbox_px"]
                padding = max(4, round(max(x2 - x1, y2 - y1) * .04))
                ix1, iy1 = max(0, int(x1) - padding), max(0, int(y1) - padding)
                ix2, iy2 = min(width, int(x2) + padding), min(
                    height, int(y2) + padding
                )
                crop = image[iy1:iy2, ix1:ix2]
                if crop.size:
                    crops.append(Image.fromarray(crop))
                    valid_indices.append(index)
            prompts, spans = [], []
            for concept, concept_prompts in groups.items():
                start = len(prompts)
                prompts.extend(concept_prompts)
                spans.append((concept, start, len(prompts)))
            inputs = self.processor(
                text=prompts, images=crops, return_tensors="pt", padding=True
            ).to(self.device)
            with torch.inference_mode():
                model_output = self.model(**inputs)
                logits = model_output.logits_per_image
                image_embeddings = torch.nn.functional.normalize(
                    model_output.image_embeds.float(), dim=-1
                )
            for index, row, embedding in zip(
                valid_indices, logits, image_embeddings
            ):
                group_logits = torch.stack([
                    row[start:end].max() for _, start, end in spans
                ])
                scores = group_logits.softmax(dim=0).cpu().tolist()
                probabilities = {
                    concept: round(float(score), 4)
                    for (concept, _, _), score in zip(spans, scores)
                }
                decision = semantic_decision(label, probabilities)
                is_temporal_part = label in TEMPORAL_PART_LABELS
                best_label = max(probabilities, key=probabilities.get)
                robot_occluded_dispenser = (
                    label == "dispenser"
                    and decision != "verified"
                    and best_label == "robot"
                    and output[index].get("score", 0.0) >= .28
                    and probabilities.get(label, 0.0) >= .02
                )
                part_candidate_eligible = (
                    decision == "verified"
                    or robot_occluded_dispenser
                    or (
                        decision == "uncertain"
                        and probabilities.get(label, 0.0) >= (
                            .08 if label == "dispenser" else .18
                        )
                    )
                )
                output[index].update({
                    "semantic_verifier": self.model_id,
                    "semantic_verifier_scores": probabilities,
                    "semantic_status": f"clip_{decision}",
                    "task_grounding_eligible": decision == "verified",
                    **({
                        "part_candidate_eligible": part_candidate_eligible,
                        "part_candidate_reason": (
                            "possible_robot_occlusion"
                            if robot_occluded_dispenser
                            else f"clip_{decision}"
                        ),
                    } if is_temporal_part else {}),
                    "appearance_embedding": [
                        round(float(value), 5) for value in embedding.cpu()
                    ],
                    "appearance_encoder": self.model_id,
                })
        self._resolve_unknowns(image, output)
        return output

    def _resolve_unknowns(self, image, output: list[dict]) -> None:
        indices = [
            index for index, item in enumerate(output)
            if item["label"] == "unknown"
        ]
        if not indices:
            return
        height, width = image.shape[:2]
        crops, valid_indices = [], []
        for index in indices:
            x1, y1, x2, y2 = output[index]["bbox_px"]
            padding = max(4, round(max(x2 - x1, y2 - y1) * .04))
            crop = image[
                max(0, int(y1) - padding):min(height, int(y2) + padding),
                max(0, int(x1) - padding):min(width, int(x2) + padding),
            ]
            if crop.size:
                crops.append(Image.fromarray(crop))
                valid_indices.append(index)
        prompts, spans = [], []
        for concept, concept_prompts in UNKNOWN_PROMPT_GROUPS.items():
            start = len(prompts)
            prompts.extend(concept_prompts)
            spans.append((concept, start, len(prompts)))
        inputs = self.processor(
            text=prompts, images=crops, return_tensors="pt", padding=True
        ).to(self.device)
        with torch.inference_mode():
            model_output = self.model(**inputs)
            logits = model_output.logits_per_image
            image_embeddings = torch.nn.functional.normalize(
                model_output.image_embeds.float(), dim=-1
            )
        for index, row, embedding in zip(valid_indices, logits, image_embeddings):
            group_logits = torch.stack([
                row[start:end].max() for _, start, end in spans
            ])
            values = group_logits.softmax(dim=0).cpu().tolist()
            probabilities = {
                concept: round(float(score), 4)
                for (concept, _, _), score in zip(spans, values)
            }
            resolved_label = unknown_resolution(probabilities)
            resolvable = resolved_label is not None
            output[index].update({
                "original_label": "unknown",
                "semantic_verifier": self.model_id,
                "semantic_verifier_scores": probabilities,
                "semantic_status": (
                    "clip_resolved_unknown" if resolvable
                    else "clip_unresolved_unknown"
                ),
                "task_grounding_eligible": resolvable,
                "appearance_embedding": [
                    round(float(value), 5) for value in embedding.cpu()
                ],
                "appearance_encoder": self.model_id,
            })
            if resolvable:
                output[index]["label"] = resolved_label
