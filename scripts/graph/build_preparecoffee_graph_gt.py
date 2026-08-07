#!/usr/bin/env python3
"""Build final hierarchical scene-task graph GT for PrepareCoffee episodes."""

from __future__ import annotations

import argparse
import concurrent.futures
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from graph_world_model.data.simulator_graph_gt import build_preparecoffee_graph_gt


def convert(args: tuple[Path, Path, Path, bool]) -> str:
    raw, dataset, output, force = args
    if output.exists() and not force:
        return "skipped"
    build_preparecoffee_graph_gt(raw, dataset, output)
    return "written"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    raws = sorted(args.raw_root.glob("episode_*.json.gz"))
    if args.limit is not None:
        raws = raws[: args.limit]
    jobs = [
        (
            raw,
            args.dataset,
            args.output_root / raw.name.replace(".json.gz", ".graph_gt.json.gz"),
            args.force,
        )
        for raw in raws
    ]
    counts = {"written": 0, "skipped": 0}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for status in pool.map(convert, jobs):
            counts[status] += 1
    print(f"graph GT: {counts['written']} written, {counts['skipped']} skipped")


if __name__ == "__main__":
    main()
