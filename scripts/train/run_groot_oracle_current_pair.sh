#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GPUS="${1:-6,7}"
BATCH="${2:-1}"
STEPS="${3:-2000}"

"${ROOT}/scripts/train/run_groot_oracle_current.sh" PrepareCoffee "${GPUS}" "${BATCH}" "${STEPS}"
"${ROOT}/scripts/train/run_groot_oracle_current.sh" KettleBoiling "${GPUS}" "${BATCH}" "${STEPS}"
