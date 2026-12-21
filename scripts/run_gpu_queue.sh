#!/usr/bin/env bash
set -euo pipefail

# Resolve the GPU once, then run each experiment in its own shell.
for task in "$@"; do
  if [[ ! -f "${task}" ]]; then
    echo "Task script not found: ${task}" >&2
    exit 1
  fi
done

REQUIRED_FREE_GB=${REQUIRED_FREE_GB:-70}
source "$(dirname "${BASH_SOURCE[0]}")/select_free_gpu.sh"
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "${CUDA_VISIBLE_DEVICES}" == *,* || "${CUDA_VISIBLE_DEVICES}" == -1 ]]; then
  echo "Select a single GPU for the queue when REQUIRED_FREE_GB=0." >&2
  exit 2
fi
echo "All queued tasks will use CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

# Derive a separate run name for every model and seed.
unset RUN_NAME
for task in "$@"; do
  echo "Starting: ${task}"
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" REQUIRED_FREE_GB=0 bash "${task}"
  echo "Finished: ${task}"
done
