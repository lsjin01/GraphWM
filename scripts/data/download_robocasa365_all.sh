#!/usr/bin/env bash
set -euo pipefail

ROOT="/data1/miplab/sjLee"
PYTHON="${ROOT}/envs/graphmem/bin/python"
ROBOCASA="${ROOT}/robocasa365/code/robocasa"
ROBOSUITE="${ROOT}/robocasa365/code/robosuite"

export PYTHONPATH="${ROBOCASA}:${ROBOSUITE}${PYTHONPATH:+:${PYTHONPATH}}"

# Extracted datasets are skipped, so restarting this launcher resumes at the
# dataset level without overwriting the existing target/composite collection.
printf 'y\n' | "${PYTHON}" -m robocasa.scripts.download_datasets --all
