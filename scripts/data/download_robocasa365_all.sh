#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/paths.sh"
PYTHON="${GWM_PYTHON}"
ROBOCASA="${ROBOCASA_ROOT}"
ROBOSUITE="${ROBOSUITE_ROOT}"

export PYTHONPATH="${ROBOCASA}:${ROBOSUITE}${PYTHONPATH:+:${PYTHONPATH}}"

# Extracted datasets are skipped, so restarting this launcher resumes at the
# dataset level without overwriting the existing target/composite collection.
printf 'y\n' | "${PYTHON}" -m robocasa.scripts.download_datasets --all
