#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${ROOT}/scripts/lib/paths.sh"
PY="${GWM_PYTHON:-${ROOT}/.conda/graphwm/bin/python}"
DATA="${ROBOCASA_DATA_ROOT}/raw_datasets/v1.0/target/composite/PrepareCoffee/20250812/lerobot"
OUT="${ROOT}/outputs/groot_preparecoffee_decoded_cache"
LOG="${OUT}/logs"
SHARDS="${1:-32}"

mkdir -p "${OUT}" "${LOG}"
pids=()
for ((shard=0; shard<SHARDS; shard++)); do
  "${PY}" "${ROOT}/scripts/data/build_lerobot_decoded_cache.py" \
    --dataset "${DATA}" --output "${OUT}" \
    --num-shards "${SHARDS}" --shard-id "${shard}" \
    > "${LOG}/shard_${shard}.log" 2>&1 &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    failed=1
  fi
done
if ((failed)); then
  echo "One or more cache shards failed" >&2
  exit 1
fi

expected=$(find "${DATA}/videos" -type f -name '*.mp4' | wc -l)
actual=$(find "${OUT}/videos" -type f -name '*.npy' | wc -l)
if [[ "${actual}" -ne "${expected}" ]]; then
  echo "Incomplete decoded cache: expected=${expected} actual=${actual}" >&2
  exit 1
fi
touch "${OUT}/COMPLETE"
echo "PrepareCoffee decoded cache complete: files=${actual} size=$(du -sh "${OUT}" | cut -f1)"
