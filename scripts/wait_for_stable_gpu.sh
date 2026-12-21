#!/usr/bin/env bash
set -euo pipefail

# Edit this list in execution order. Paths are absolute or relative to the project root.
tasks=(
  "exps/codealpaca20k_gemma3/tasks1.sh"
  "exps/codealpaca20k_gemma3/tasks_gemma3_1b_pt_effective_update_rank32.sh"
  "exps/codealpaca20k_gemma3/tasks_gemma3_1b_pt_lora_rank32.sh"
  "exps/codealpaca20k_gemma3/tasks_gemma3_4b_pt_effective_update_rank32.sh"
  "exps/codealpaca20k_gemma3/tasks_gemma3_4b_pt_lora_rank32.sh"
  "exps/codealpaca20k_qwen3_5/tasks_qwen3_5_4b_base_effective_update_rank32.sh"
  "exps/codealpaca20k_qwen3_5/tasks_qwen3_5_4b_base_lora_rank32.sh"
)

if (( $# != 2 )) || [[ ! "$1" =~ ^[0-9]+$ || ! "$2" =~ ^([12][0-9]|30)$ ]]; then
  echo "Usage: bash $0 GPU_INDEX INTERVAL_MINUTES" >&2
  echo "Example: bash $0 3 15 (interval 10-30 minutes)" >&2
  exit 2
fi
readonly gpu_index=$((10#$1))
readonly round_seconds=$(($2 * 60))
readonly required_mib=$((70 * 1024))

cd "$(dirname "$0")/.."
if (( ${#tasks[@]} == 0 )); then
  echo "Add at least one script to the tasks array." >&2
  exit 2
fi
for task in "${tasks[@]}"; do
  if [[ ! -f "$task" || ! -r "$task" ]]; then
    echo "Cannot read task script: $task" >&2
    exit 2
  fi
done
if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi not found" >&2
  exit 2
fi

log() {
  printf '[%(%F %T)T] GPU %s  %s\n' -1 "$gpu_index" "$*"
}

while true; do
  round_start=$SECONDS
  round_uuid=""
  passed=0
  for sample in 1 2 3; do
    if (( sample > 1 )); then
      sleep 20
    fi
    if ! row=$(nvidia-smi -i "$gpu_index" --query-gpu=index,uuid,memory.free --format=csv,noheader,nounits); then
      log "Check $sample/3 failed to query nvidia-smi"
      continue
    fi
    IFS=, read -r index uuid free_mib <<< "${row//[[:blank:]]/}"
    if [[ "$row" == *$'\n'* || "$index" != "$gpu_index" || ! "$uuid" =~ ^GPU-[[:alnum:]-]+$ || ! "$free_mib" =~ ^[0-9]+$ ]]; then
      log "Check $sample/3 returned invalid data: $row"
      continue
    fi
    round_uuid=${round_uuid:-$uuid}
    log "Check $sample/3  free=$free_mib MiB  required=$required_mib MiB"
    if [[ "$uuid" == "$round_uuid" ]] && (( 10#$free_mib >= required_mib )); then
      passed=$((passed + 1))
    fi
  done

  if (( passed == 3 )); then
    break
  fi
  # Measure the long interval between round starts, including the two short sleeps.
  remaining=$((round_start + round_seconds - SECONDS))
  if (( remaining > 0 )); then
    log "$passed/3 checks passed. Next round in ${remaining}s."
    sleep "$remaining"
  fi
done

# Keep the verified physical device even if CUDA enumerates GPUs differently.
export CUDA_VISIBLE_DEVICES="$round_uuid"
export REQUIRED_FREE_GB=0
for task in "${tasks[@]}"; do
  log "Starting $task with CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  bash -- "$task"
done
