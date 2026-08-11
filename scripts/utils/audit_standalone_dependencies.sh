#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

SEARCH_GLOBS=(
  --glob '!outputs/**'
  --glob '!graph_cache/**'
  --glob '!viz/**'
  --glob '!third_party/**'
  --glob '!.git/**'
  --glob '!*.pyc'
  --glob '!scripts/utils/audit_standalone_dependencies.sh'
)

blocking=0

echo "[1/3] future_inverse_dynamics references"
if rg -n "${SEARCH_GLOBS[@]}" 'future_inverse_dynamics' \
  src scripts tests configs pyproject.toml README.md usage.md 2>/dev/null; then
  blocking=1
else
  echo "none"
fi

echo
echo "[2/3] user-specific absolute paths in executable/configuration files"
if rg -n "${SEARCH_GLOBS[@]}" '/data1/miplab/sjLee' \
  src scripts tests configs pyproject.toml README.md usage.md 2>/dev/null; then
  blocking=1
else
  echo "none"
fi

echo
echo "[3/3] Python path injection"
if rg -n "${SEARCH_GLOBS[@]}" 'sys\.path|PYTHONPATH=' \
  src scripts tests 2>/dev/null; then
  echo "review required (not automatically blocking)"
else
  echo "none"
fi

echo
if (( blocking )); then
  echo "STATUS: NOT STANDALONE"
  exit 1
fi

echo "STATUS: STANDALONE"
