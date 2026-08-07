"""Attach aligned deployment-available action/proprio evidence to a cache."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from graph_world_model.perception.control_evidence import load_control_evidence  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--actions-npz", type=Path)
    parser.add_argument("--proprio-npz", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text())
    states = load_control_evidence(
        payload["frame_count"], args.actions_npz, args.proprio_npz
    )
    for frame, control_state in zip(payload["graph"]["frames"], states):
        frame["control_state"] = control_state
    payload.setdefault("provenance", {})["control_evidence"] = {
        "actions_npz": str(args.actions_npz) if args.actions_npz else None,
        "proprio_npz": str(args.proprio_npz) if args.proprio_npz else None,
        "gt_holding_near_stage_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {args.output}: {len(states)} aligned control states")


if __name__ == "__main__":
    main()
