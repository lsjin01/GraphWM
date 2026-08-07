#!/usr/bin/env python3
"""Write the official RoboCasa pretrain300 task names without copying data."""

import argparse
from pathlib import Path

from robocasa.utils.dataset_registry import PRETRAINING_TASKS


parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
tasks = PRETRAINING_TASKS["pretrain300"]
if len(tasks) != 300 or len(set(tasks)) != 300:
    raise RuntimeError("official pretrain300 registry is not exactly 300 unique tasks")
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text("\n".join(tasks) + "\n")
print(f"wrote {len(tasks)} tasks to {args.output}")
