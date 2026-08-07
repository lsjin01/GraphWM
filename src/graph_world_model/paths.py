"""Portable project path resolution.

Datasets, simulators, checkpoints, and generated artifacts are deliberately
kept outside package code. Callers may override every machine-specific path
through environment variables.
"""

from __future__ import annotations

import os
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parents[1]


def _path_from_env(name: str, default: Path | None = None) -> Path | None:
    value = os.environ.get(name)
    if value:
        return Path(value).expanduser().resolve()
    return default.resolve() if default is not None else None


def robocasa_data_root() -> Path | None:
    """Return the configured RoboCasa365 data root, if one was supplied."""

    return _path_from_env("ROBOCASA_DATA_ROOT")


def output_root() -> Path:
    return _path_from_env("GWM_OUTPUT_ROOT", PROJECT_ROOT / "outputs")  # type: ignore[return-value]


def cache_root() -> Path:
    return _path_from_env("GWM_CACHE_ROOT", PROJECT_ROOT / "graph_cache")  # type: ignore[return-value]


def checkpoint_root() -> Path:
    return _path_from_env(  # type: ignore[return-value]
        "GWM_CHECKPOINT_ROOT", PROJECT_ROOT / "checkpoints"
    )


def require_path(path: Path | None, *, variable: str, purpose: str) -> Path:
    if path is None:
        raise SystemExit(
            f"{purpose} is not configured. Set {variable} or pass the corresponding CLI option."
        )
    if not path.exists():
        raise SystemExit(f"{purpose} does not exist: {path}")
    return path
