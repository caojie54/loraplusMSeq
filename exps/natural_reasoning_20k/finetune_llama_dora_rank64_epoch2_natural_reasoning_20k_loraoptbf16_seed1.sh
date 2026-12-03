#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

METHOD=lora \
USE_DORA=true \
NUM_TRAIN_EPOCHS=2 \
SAVE_MERGED_MODEL=true \
LORA_OPTIMIZER_DTYPE=bf16 \
DATASET_PATH=/data/user/cj/projects/loraplusMSeq/datasets/natural_reasoning_20k \
EVAL_DATA_PATH=/data/user/cj/projects/loraplusMSeq/datasets/natural_reasoning_eval \
RANK=64 \
LORA_LR=1e-4 \
MODULE_LR=1e-5 \
MAX_LENGTH=1536 \
TRAIN_BATCH_SIZE=2 \
GRADIENT_ACCUMULATION_STEPS=16 \
WARMUP_STEPS=50 \
GRADIENT_CHECKPOINTING=false \
SEED=1 \
TEST_MAX_NEW_TOKENS=1536 \
TEST_BATCH_SIZE=64 \
NATURAL_REASONING_BENCHMARKS="gpqa_diamond math_500 mmlu_pro_500" \
REQUIRED_FREE_GB=70 \
bash task_natural_reasoning.sh
