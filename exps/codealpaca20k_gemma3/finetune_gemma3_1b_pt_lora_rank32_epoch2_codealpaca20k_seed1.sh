#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

export BASE_MODEL_PATH=google/gemma-3-1b-pt
export METHOD=lora
export RANK=32
export COMP_RATIO=0.026095
export NUM_TRAIN_EPOCHS=2
export SEED=1
export LORA_OPTIMIZER_DTYPE=bf16
export LORA_LR=1e-4
export SAVE_MERGED_MODEL=true
export MAX_LENGTH=512
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
export GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-2}
export WARMUP_STEPS=50
export GRADIENT_CHECKPOINTING=false
export TEST_MAX_NEW_TOKENS=512
export TEST_BATCH_SIZE=${TEST_BATCH_SIZE:-128}
export EVAL_STEPS=100

bash task_codealpaca20k.sh
