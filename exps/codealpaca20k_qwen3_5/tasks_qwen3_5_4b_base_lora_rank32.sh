#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

bash ../../scripts/run_gpu_queue.sh \
  finetune_qwen3_5_4b_base_lora_rank32_epoch2_codealpaca20k_seed0.sh \
  finetune_qwen3_5_4b_base_lora_rank32_epoch2_codealpaca20k_seed1.sh \
  finetune_qwen3_5_4b_base_lora_rank32_epoch2_codealpaca20k_seed2.sh
