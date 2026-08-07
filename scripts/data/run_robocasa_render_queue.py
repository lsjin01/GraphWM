#!/usr/bin/env python3
"""Run multiple render manifests in order, resuming completed episodes."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    runner = Path(__file__).with_name("run_robocasa_render_manifest.py")
    for manifest in args.manifest:
        command = [sys.executable, str(runner), "--manifest", str(manifest)]
        if args.force:
            command.append("--force")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
