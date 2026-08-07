#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOCK="${ROOT}/third_party/THIRD_PARTY.lock"

clone_pinned() {
  local name="$1" repo="$2" revision="$3" destination="${ROOT}/third_party/$1"
  if [[ ! -d "${destination}/.git" ]]; then
    git clone "${repo}" "${destination}"
  fi
  git -C "${destination}" fetch origin "${revision}"
  git -C "${destination}" checkout --detach "${revision}"
}

while IFS='|' read -r raw_name raw_repo raw_revision; do
  name="$(echo "${raw_name}" | xargs)"
  repo="$(echo "${raw_repo}" | xargs)"
  revision="$(echo "${raw_revision}" | xargs)"
  [[ -z "${name}" || "${name}" == \#* ]] && continue
  clone_pinned "${name}" "${repo}" "${revision}"
done < "${LOCK}"

git -C "${ROOT}/third_party/diffusion_policy" apply \
  "${ROOT}/patches/diffusion_policy.patch"
cp -a "${ROOT}/patches/diffusion_policy_overlay/." \
  "${ROOT}/third_party/diffusion_policy/"

echo "Pinned third-party implementations are ready."
