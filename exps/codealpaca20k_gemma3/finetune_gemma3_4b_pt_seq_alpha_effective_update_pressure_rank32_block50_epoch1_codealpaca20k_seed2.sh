#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

export BASE_MODEL_PATH=google/gemma-3-4b-pt
export METHOD=alpha
export ALPHA_SCORE=lora_effective_update_pressure
export ALPHA_CANDIDATE_RATIO=0.04158
export ALPHA_UNIFORM_MIX=0.1
export RANK=32
export COMP_RATIO=0.01386
export SELECTION_INTERVAL=50
export NUM_TRAIN_EPOCHS=1
export SEED=2
export LORA_OPTIMIZER_DTYPE=bf16
export MODULE_OPTIMIZER_DTYPE=fp32
export MODULE_OPTIMIZER_STATE_STRATEGY=reset_offload
export SAVE_MERGED_MODEL=true
export LORA_LR=1e-4
export MODULE_LR=1e-5
export MAX_LENGTH=512
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-8}
export GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-4}
export WARMUP_STEPS=50
export GRADIENT_CHECKPOINTING=false
export TEST_MAX_NEW_TOKENS=512
export TEST_BATCH_SIZE=${TEST_BATCH_SIZE:-32}
export EVAL_STEPS=100

bash task_codealpaca20k.sh
