#!/usr/bin/env bash
# Shared, relocatable paths for all shell entry points.

GWM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GWM_PYTHON="${GWM_PYTHON:-$(command -v python3 || command -v python)}"
ROBOCASA_DATA_ROOT="${ROBOCASA_DATA_ROOT:-${GWM_ROOT}/../robocasa365}"
ROBOCASA_ROOT="${ROBOCASA_ROOT:-${ROBOCASA_DATA_ROOT}/code/robocasa}"
ROBOSUITE_ROOT="${ROBOSUITE_ROOT:-${ROBOCASA_DATA_ROOT}/code/robosuite}"
DIFFUSION_POLICY_ROOT="${DIFFUSION_POLICY_ROOT:-${GWM_ROOT}/third_party/diffusion_policy}"
GROOT_ROOT="${GROOT_ROOT:-${GWM_ROOT}/third_party/Isaac-GR00T}"
GWM_OUTPUT_ROOT="${GWM_OUTPUT_ROOT:-${GWM_ROOT}/outputs}"
GWM_CACHE_ROOT="${GWM_CACHE_ROOT:-${GWM_ROOT}/graph_cache}"
GWM_CHECKPOINT_ROOT="${GWM_CHECKPOINT_ROOT:-${GWM_ROOT}/checkpoints}"

export GWM_ROOT GWM_PYTHON ROBOCASA_DATA_ROOT ROBOCASA_ROOT ROBOSUITE_ROOT
export DIFFUSION_POLICY_ROOT GROOT_ROOT GWM_OUTPUT_ROOT GWM_CACHE_ROOT GWM_CHECKPOINT_ROOT

gwm_python_tool() {
  local tool="$1"
  local candidate
  candidate="$(dirname "${GWM_PYTHON}")/${tool}"
  if [[ -x "${candidate}" ]]; then
    printf '%s\n' "${candidate}"
  else
    command -v "${tool}"
  fi
}
