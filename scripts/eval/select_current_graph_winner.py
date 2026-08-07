#!/usr/bin/env python3
"""Select graph-token vs combined using paired 50-seed closed-loop SR."""

import argparse
import json
from pathlib import Path


def load_rewards(root: Path) -> dict[int, float]:
    rewards = {}
    for path in sorted(root.glob("gpu*/PrepareCoffee/eval_log.json")):
        for key, value in json.loads(path.read_text()).items():
            if key.startswith("test/sim_max_reward_"):
                rewards[int(key.rsplit("_", 1)[-1])] = float(value)
    return rewards


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    expected = set(range(900000, 900050))
    token = load_rewards(args.root / "graph_token")
    combined = load_rewards(args.root / "open_residual_graph_token")
    for name, values in (("graph_token", token), ("combined", combined)):
        if set(values) != expected:
            raise SystemExit(f"{name}: expected paired seeds 900000-900049, got {len(values)}")

    token_success = sum(value > 0 for value in token.values())
    combined_success = sum(value > 0 for value in combined.values())
    # A tie goes to the simpler graph-token adapter.
    if combined_success > token_success:
        winner = "combined"
        condition = "predicted_goal_graph_open_residual_token_fair_bs192"
    else:
        winner = "graph_token"
        condition = "predicted_goal_graph_token_fair_bs192"
    result = {
        "protocol": "paired closed-loop",
        "seeds": [900000, 900049],
        "graph_token": {"successes": token_success, "rollouts": 50},
        "combined": {"successes": combined_success, "rollouts": 50},
        "winner": winner,
        "future_condition": condition,
        "tie_break": "graph_token (fewer parameters)",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(condition)


if __name__ == "__main__":
    main()
