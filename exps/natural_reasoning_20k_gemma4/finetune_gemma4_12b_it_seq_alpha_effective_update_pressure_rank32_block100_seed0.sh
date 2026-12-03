#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

# Inherit CUDA_VISIBLE_DEVICES, or scan all GPUs when unset.
export METHOD=alpha
export SAVE_MERGED_MODEL=true
export BASE_MODEL_PATH=${BASE_MODEL_PATH:-google/gemma-4-12B-it}
export DATASET_PATH=${DATASET_PATH:-/data/user/cj/projects/loraplusMSeq/datasets/natural_reasoning_20k}
export OUTPUT_ROOT=${OUTPUT_ROOT:-/data/user/cj/data2/experiments/loraplusMSeq/outputs/natural-reasoning-20k/gemma-4-12b-it}
export RANK=${RANK:-32}
export COMP_RATIO=${COMP_RATIO:-0.01097}
export ALPHA_CANDIDATE_RATIO=${ALPHA_CANDIDATE_RATIO:-0.03290}
export SELECTION_INTERVAL=${SELECTION_INTERVAL:-100}
export NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-1}
export SEED=${SEED:-0}
export LORA_OPTIMIZER_DTYPE=${LORA_OPTIMIZER_DTYPE:-bf16}
export MODULE_OPTIMIZER_DTYPE=${MODULE_OPTIMIZER_DTYPE:-fp32}
export MODULE_OPTIMIZER_STATE_STRATEGY=${MODULE_OPTIMIZER_STATE_STRATEGY:-reset_offload}
export LORA_LR=${LORA_LR:-1e-4}
export MODULE_LR=${MODULE_LR:-1e-5}
export MAX_LENGTH=${MAX_LENGTH:-1400}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-2}
export GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-16}
export GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-false}
export ALPHA_SCORE=${ALPHA_SCORE:-lora_effective_update_pressure}
export ALPHA_SAMPLING_TEMPERATURE=${ALPHA_SAMPLING_TEMPERATURE:-1.0}
export ALPHA_UNIFORM_MIX=${ALPHA_UNIFORM_MIX:-0.1}
export ALPHA_SCORE_GAMMA=${ALPHA_SCORE_GAMMA:-1.0}
export ALPHA_GROUP_NORM=${ALPHA_GROUP_NORM:-none}
export REQUIRED_FREE_GB=${REQUIRED_FREE_GB:-70}

export EVAL_DATA_PATH=${EVAL_DATA_PATH:-/data/user/cj/projects/loraplusMSeq/datasets/natural_reasoning_eval}
export EVAL_AFTER_TRAIN=${EVAL_AFTER_TRAIN:-0}
export TEST_MAX_NEW_TOKENS=${TEST_MAX_NEW_TOKENS:-1536}
export TEST_BATCH_SIZE=${TEST_BATCH_SIZE:-2}

bash task_natural_reasoning.sh
