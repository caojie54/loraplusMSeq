#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL_PATH=google/gemma-3-4b-pt \
OUTPUT_ROOT=/data/user/cj/experiments/loraplusMSeq/outputs/natural-reasoning-20k/gemma-3-4b-pt \
METHOD=lora \
USE_DORA=true \
RANK=64 \
NUM_TRAIN_EPOCHS=2 \
SEED=1 \
LORA_OPTIMIZER_DTYPE=bf16 \
LORA_LR=1e-4 \
SAVE_MERGED_MODEL=true \
MAX_LENGTH=1536 \
TRAIN_BATCH_SIZE=2 \
GRADIENT_ACCUMULATION_STEPS=16 \
GRADIENT_CHECKPOINTING=false \
REQUIRED_FREE_GB=70 \
TEST_MAX_NEW_TOKENS=1536 \
TEST_BATCH_SIZE=120 \
bash task_natural_reasoning.sh
