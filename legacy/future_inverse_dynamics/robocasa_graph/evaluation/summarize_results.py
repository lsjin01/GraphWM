"""Create paper-ready summaries from paired RoboCasa closed-loop results."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / denominator
    return center - radius, center + radius


def load_run(path: Path) -> dict:
    run = json.loads(path.read_text())
    run["source"] = str(path)
    run["label"] = run.get("label") or path.parent.name
    return run


def trial_map(run: dict, task: str) -> dict[int, bool]:
    return {int(t["seed"]): bool(t["success"])
            for t in run["tasks"][task]["trials"] if "error" not in t}


def summarize(runs: list[dict], baseline: int = 0) -> dict:
    if not runs:
        raise ValueError("at least one result file is required")
    tasks = sorted(runs[baseline]["tasks"])
    for run in runs:
        if sorted(run["tasks"]) != tasks:
            raise ValueError("all runs must contain exactly the same tasks")
    output = {"baseline": runs[baseline]["label"], "tasks": tasks, "runs": []}
    base = runs[baseline]
    for run in runs:
        wins = losses = ties = successes = total = errors = 0
        per_task = {}
        for task in tasks:
            if run["tasks"][task].get("horizon") != base["tasks"][task].get("horizon"):
                raise ValueError(f"horizon mismatch for {task}")
            raw_trials = run["tasks"][task]["trials"]
            errors += sum("error" in trial for trial in raw_trials)
            current = trial_map(run, task)
            reference = trial_map(base, task)
            if set(current) != set(reference):
                raise ValueError(f"valid seed mismatch for {task}")
            task_successes = sum(current.values())
            successes += task_successes
            total += len(current)
            lo, hi = wilson(task_successes, len(current))
            per_task[task] = {"successes": task_successes, "trials": len(current),
                              "rate": task_successes / max(len(current), 1),
                              "wilson95": [lo, hi]}
            for seed, value in current.items():
                delta = int(value) - int(reference[seed])
                wins += delta > 0
                losses += delta < 0
                ties += delta == 0
        lo, hi = wilson(successes, total)
        output["runs"].append({
            "label": run["label"], "policy": run.get("policy"),
            "policy_args": run.get("policy_args", {}), "source": run["source"],
            "successes": successes, "trials": total, "errors_excluded": errors,
            "micro_success_rate": successes / max(total, 1), "wilson95": [lo, hi],
            "paired_vs_baseline": {"wins": wins, "losses": losses, "ties": ties},
            "per_task": per_task,
        })
    return output


def markdown(summary: dict) -> str:
    lines = ["# RoboCasa closed-loop summary", "",
             f"Baseline: `{summary['baseline']}`. Errors are excluded and reported.", "",
             "| Run | Success | Micro rate (95% Wilson CI) | W/L/T vs baseline | Errors |",
             "|---|---:|---:|---:|---:|"]
    for run in summary["runs"]:
        lo, hi = run["wilson95"]
        pair = run["paired_vs_baseline"]
        lines.append(f"| {run['label']} | {run['successes']}/{run['trials']} | "
                     f"{100*run['micro_success_rate']:.1f}% "
                     f"[{100*lo:.1f}, {100*hi:.1f}] | "
                     f"{pair['wins']}/{pair['losses']}/{pair['ties']} | "
                     f"{run['errors_excluded']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--baseline", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = summarize([load_run(path) for path in args.results], args.baseline)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    args.out.with_suffix(".md").write_text(markdown(result))


if __name__ == "__main__":
    main()
