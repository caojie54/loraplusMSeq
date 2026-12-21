#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

bash ../../scripts/run_gpu_queue.sh \
  finetune_gemma3_4b_pt_seq_alpha_effective_update_pressure_rank32_block50_epoch1_codealpaca20k_seed0.sh \
  finetune_gemma3_4b_pt_seq_alpha_effective_update_pressure_rank32_block50_epoch1_codealpaca20k_seed1.sh \
  finetune_gemma3_4b_pt_seq_alpha_effective_update_pressure_rank32_block50_epoch1_codealpaca20k_seed2.sh
