#!/usr/bin/env python3
"""Build the leakage-safe PrepareCoffee split and VLA ablation manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


SPLIT_LAYOUTS = {
    "train": set(range(1, 8)),
    "validation": {8},
    "test": {9, 10},
}


def object_identity(ep_meta: dict) -> str | None:
    for config in ep_meta.get("object_cfgs", []):
        if config.get("name") == "obj":
            path = config.get("info", {}).get("mjcf_path")
            return Path(path).stem if path else None
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--render-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    splits: dict[str, list[dict]] = {name: [] for name in SPLIT_LAYOUTS}
    seen_episodes: set[int] = set()
    for episode_dir in sorted((args.dataset / "extras").glob("episode_*")):
        episode = int(episode_dir.name.removeprefix("episode_"))
        meta = json.loads((episode_dir / "ep_meta.json").read_text(encoding="utf-8"))
        layout = int(meta["layout_id"])
        style = int(meta["style_id"])
        split = next(name for name, ids in SPLIT_LAYOUTS.items() if layout in ids)
        if episode in seen_episodes:
            raise ValueError(f"duplicate episode: {episode}")
        seen_episodes.add(episode)
        stem = f"episode_{episode:06d}"
        compressed_gt = args.render_root / "sim_gt" / f"{stem}.json.gz"
        legacy_gt = args.render_root / "sim_gt" / f"{stem}.json"
        sim_gt = compressed_gt if compressed_gt.exists() else legacy_gt
        video = args.render_root / "videos" / f"{stem}.mp4"
        splits[split].append(
            {
                "episode": episode,
                "layout_id": layout,
                "style_id": style,
                "object_instance": object_identity(meta),
                "instruction": meta.get("lang"),
                "sim_gt": str(sim_gt.resolve()),
                "video": str(video.resolve()),
                "ready": sim_gt.exists(),
            }
        )

    layout_sets = {
        name: {item["layout_id"] for item in episodes}
        for name, episodes in splits.items()
    }
    names = list(layout_sets)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            if layout_sets[left] & layout_sets[right]:
                raise ValueError(f"layout leakage between {left} and {right}")

    payload = {
        "schema_version": 1,
        "task": "PrepareCoffee",
        "split_policy": {
            "unit": "episode",
            "group_key": "layout_id",
            "train_layouts": sorted(SPLIT_LAYOUTS["train"]),
            "validation_layouts": sorted(SPLIT_LAYOUTS["validation"]),
            "test_layouts": sorted(SPLIT_LAYOUTS["test"]),
            "test_claim": "unseen layout/style generalization within PrepareCoffee",
        },
        "counts": {name: len(items) for name, items in splits.items()},
        "ready_counts": {
            name: sum(item["ready"] for item in items) for name, items in splits.items()
        },
        "splits": splits,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"counts": payload["counts"], "ready_counts": payload["ready_counts"]}, indent=2))


if __name__ == "__main__":
    main()
