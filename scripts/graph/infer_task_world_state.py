"""Add task-conditioned ternary predicates to a fused episode graph."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from graph_world_model.perception.world_state import add_temporal_world_states  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = add_temporal_world_states(json.loads(args.input.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")))
    counts = {"true": 0, "false": 0, "unknown": 0}
    for frame in payload["frames"]:
        for state in frame["world_state"]:
            counts[state["truth"]] += 1
    print(f"wrote {args.output}: {len(payload['world_state_contract']['queries'])} queries, {counts}")


if __name__ == "__main__":
    main()
