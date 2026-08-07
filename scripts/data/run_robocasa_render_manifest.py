#!/usr/bin/env python3
"""Run one render manifest sequentially with resume and failure logging."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    failed = []
    for index, job in enumerate(manifest["jobs"], start=1):
        outputs = [Path(job["output"])]
        if job.get("video"):
            outputs.append(Path(job["video"]))
        if not args.force and all(path.exists() for path in outputs):
            print(f"[{index}/{manifest['num_jobs']}] skip episode {job['episode']}")
            continue
        print(f"[{index}/{manifest['num_jobs']}] episode {job['episode']}")
        if args.dry_run:
            print(job["command"])
            continue
        result = subprocess.run(shlex.split(job["command"]), check=False)
        if result.returncode:
            failed.append({"episode": job["episode"], "returncode": result.returncode})

    status_path = args.manifest.with_suffix(".status.json")
    status_path.write_text(json.dumps({"failed": failed}, indent=2), encoding="utf-8")
    if failed:
        raise SystemExit(f"{len(failed)} jobs failed; see {status_path}")


if __name__ == "__main__":
    main()
