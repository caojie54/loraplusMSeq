#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# source /mnt/petrelfs/caojie1/anaconda3/etc/profile.d/conda.sh
# conda activate loraplusm

export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}

METHOD=${METHOD:-alpha}
USE_DORA=${USE_DORA:-false}
case "${USE_DORA,,}" in
  true|1|yes|y|t) USE_DORA=true ;;
  false|0|no|n|f) USE_DORA=false ;;
  *) echo "Invalid USE_DORA=${USE_DORA}: expected a boolean" >&2; exit 2 ;;
esac
if [[ "${USE_DORA}" == true && "${METHOD}" != lora ]]; then
  echo "USE_DORA=true requires METHOD=lora" >&2
  exit 2
fi
BASE_MODEL_PATH=${BASE_MODEL_PATH:-meta-llama/Llama-3.1-8B}
# Derive the default model label from a Hub ID or local model directory.
MODEL_TAG=${BASE_MODEL_PATH%/}
MODEL_TAG=${MODEL_TAG##*/}
MODEL_TAG=${MODEL_TAG,,}
DATASET_PATH=${DATASET_PATH:-/data/user/cj/projects/loraplusMSeq/datasets/natural_reasoning_20k}
EVAL_DATA_PATH=${EVAL_DATA_PATH:-/data/user/cj/projects/loraplusMSeq/datasets/natural_reasoning_eval}
OUTPUT_ROOT=${OUTPUT_ROOT:-/data/user/cj/data2/experiments/loraplusMSeq/outputs/natural-reasoning-20k/${MODEL_TAG}}
RANK=${RANK:-64}
LORA_LR=${LORA_LR:-1e-4}
MODULE_LR=${MODULE_LR:-1e-5}
LORA_DROPOUT=${LORA_DROPOUT:-0.0}
SEED=${SEED:-0}
COMP_RATIO=${COMP_RATIO:-0.02}
SELECTION_INTERVAL=${SELECTION_INTERVAL:-50}
ALPHA_SCORE=${ALPHA_SCORE:-lora_grad_norm}
ALPHA_CANDIDATE_RATIO=${ALPHA_CANDIDATE_RATIO:-0}
ALPHA_SAMPLING_TEMPERATURE=${ALPHA_SAMPLING_TEMPERATURE:-1.0}
ALPHA_UNIFORM_MIX=${ALPHA_UNIFORM_MIX:-0.1}
ALPHA_SCORE_GAMMA=${ALPHA_SCORE_GAMMA:-1.0}
ALPHA_GROUP_NORM=${ALPHA_GROUP_NORM:-none}
LORA_OPTIMIZER_RESET_STRATEGY=${LORA_OPTIMIZER_RESET_STRATEGY:-keep}
LORA_OPTIMIZER_DTYPE=${LORA_OPTIMIZER_DTYPE:-bf16}
MODULE_OPTIMIZER_DTYPE=${MODULE_OPTIMIZER_DTYPE:-bf16}
MODULE_GRADIENT_MODE=${MODULE_GRADIENT_MODE:-full}
RESIDUAL_RTOL=${RESIDUAL_RTOL:-1e-4}
MODULE_OPTIMIZER_STATE_STRATEGY=${MODULE_OPTIMIZER_STATE_STRATEGY:-reset_offload}

if [[ "${METHOD}" == "lora" ]]; then
  NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-2}
  SAVE_MERGED_MODEL=${SAVE_MERGED_MODEL:-${USE_DORA}}
else
  NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-1}
  SAVE_MERGED_MODEL=${SAVE_MERGED_MODEL:-true}
fi

METHOD_DESC="${METHOD}"
if [[ "${USE_DORA}" == true ]]; then
  METHOD_DESC=dora
fi
if [[ "${METHOD}" == "alpha" ]]; then
  if [[ "${ALPHA_SCORE}" == "lora_grad_norm" ]]; then
    METHOD_DESC="${METHOD_DESC}-gradnorm"
  elif [[ "${ALPHA_SCORE}" == "lora_grad_norm_min" ]]; then
    METHOD_DESC="${METHOD_DESC}-gradnormmin"
  elif [[ "${ALPHA_SCORE}" == "lora_effective_update_pressure" ]]; then
    METHOD_DESC="${METHOD_DESC}-effectivepressure"
  elif [[ "${ALPHA_SCORE}" == "lora_effective_update_pressure_min" ]]; then
    METHOD_DESC="${METHOD_DESC}-effectivepressuremin"
  else
    METHOD_DESC="${METHOD_DESC}-${ALPHA_SCORE}"
  fi
  if [[ "${ALPHA_CANDIDATE_RATIO}" != "0" ]]; then
    METHOD_DESC="${METHOD_DESC}-candidate${ALPHA_CANDIDATE_RATIO}"
  fi
  if [[ "${ALPHA_UNIFORM_MIX}" != "0.1" ]]; then
    METHOD_DESC="${METHOD_DESC}-uni${ALPHA_UNIFORM_MIX}"
  fi
fi
if [[ "${MODULE_OPTIMIZER_STATE_STRATEGY}" != "reset_offload" ]]; then
  METHOD_DESC="${METHOD_DESC}-moduleopt-${MODULE_OPTIMIZER_STATE_STRATEGY}"
fi
if [[ "${LORA_OPTIMIZER_DTYPE}" != "bf16" ]]; then
  METHOD_DESC="${METHOD_DESC}-loraopt-${LORA_OPTIMIZER_DTYPE}"
fi
if [[ "${MODULE_OPTIMIZER_DTYPE}" != "bf16" ]]; then
  METHOD_DESC="${METHOD_DESC}-moduleoptdtype-${MODULE_OPTIMIZER_DTYPE}"
fi
if [[ "${MODULE_GRADIENT_MODE}" != "full" ]]; then
  METHOD_DESC="${METHOD_DESC}-modulegrad-${MODULE_GRADIENT_MODE}"
fi

RUN_NAME=${RUN_NAME:-${MODEL_TAG}-seq-${METHOD_DESC}-qkvogateupdown-rank${RANK}-natural-reasoning-20k-epoch${NUM_TRAIN_EPOCHS}-ratio${COMP_RATIO}-block${SELECTION_INTERVAL}-loralr${LORA_LR}-modulelr${MODULE_LR}-seed${SEED}}
EVAL_AFTER_TRAIN=${EVAL_AFTER_TRAIN:-1}
MAX_LENGTH=${MAX_LENGTH:-1536}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-4}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-8}
WARMUP_STEPS=${WARMUP_STEPS:-50}
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-false}
REQUIRED_FREE_GB=${REQUIRED_FREE_GB:-75}
TEST_MAX_NEW_TOKENS=${TEST_MAX_NEW_TOKENS:-1536}
TEST_BATCH_SIZE=${TEST_BATCH_SIZE:-64}
NATURAL_REASONING_BENCHMARKS=${NATURAL_REASONING_BENCHMARKS:-gpqa_diamond math_500 mmlu_pro_500}

source scripts/select_free_gpu.sh

python train.py \
  --model_path="${BASE_MODEL_PATH}" \
  --data_path="${DATASET_PATH}" \
  --method="${METHOD}" \
  --use_dora="${USE_DORA}" \
  --lora_rank="${RANK}" \
  --lora_dropout="${LORA_DROPOUT}" \
  --target_modules \
  q_proj \
  k_proj \
  v_proj \
  o_proj \
  gate_proj \
  up_proj \
  down_proj \
  --max_length="${MAX_LENGTH}" \
  --batch_size="${TRAIN_BATCH_SIZE}" \
  --gradient_accumulation_steps="${GRADIENT_ACCUMULATION_STEPS}" \
  --num_train_epochs="${NUM_TRAIN_EPOCHS}" \
  --eval_steps="${EVAL_STEPS:-0}" \
  --learning_rate="${LORA_LR}" \
  --module_learning_rate="${MODULE_LR}" \
  --lr_scheduler_type=constant_with_warmup \
  --warmup_steps="${WARMUP_STEPS}" \
  --weight_decay=0.0 \
  --selection_interval="${SELECTION_INTERVAL}" \
  --compensation_ratio="${COMP_RATIO}" \
  --alpha_score="${ALPHA_SCORE}" \
  --alpha_candidate_ratio="${ALPHA_CANDIDATE_RATIO}" \
  --alpha_sampling_temperature="${ALPHA_SAMPLING_TEMPERATURE}" \
  --alpha_uniform_mix="${ALPHA_UNIFORM_MIX}" \
  --alpha_score_gamma="${ALPHA_SCORE_GAMMA}" \
  --alpha_group_norm="${ALPHA_GROUP_NORM}" \
  --lora_optimizer_reset_strategy="${LORA_OPTIMIZER_RESET_STRATEGY}" \
  --module_optimizer_state_strategy="${MODULE_OPTIMIZER_STATE_STRATEGY}" \
  --lora_optimizer_dtype="${LORA_OPTIMIZER_DTYPE}" \
  --module_optimizer_dtype="${MODULE_OPTIMIZER_DTYPE}" \
  --module_gradient_mode="${MODULE_GRADIENT_MODE}" \
  --residual_rtol="${RESIDUAL_RTOL}" \
  --seed="${SEED}" \
  --gradient_checkpointing="${GRADIENT_CHECKPOINTING}" \
  --save_merged_model="${SAVE_MERGED_MODEL}" \
  --output_dir="${OUTPUT_ROOT}" \
  --run_name="${RUN_NAME}"

if [[ "${EVAL_AFTER_TRAIN}" == "1" ]]; then
  MODEL_DIR="${OUTPUT_ROOT}/${RUN_NAME}"
  # shellcheck disable=SC2086
  python test_natural_reasoning.py \
    --model_path="${MODEL_DIR}" \
    --data_path="${EVAL_DATA_PATH}" \
    --benchmarks ${NATURAL_REASONING_BENCHMARKS} \
    --max_new_tokens="${TEST_MAX_NEW_TOKENS}" \
    --batch_size="${TEST_BATCH_SIZE}"

  # shellcheck disable=SC2086
  python evaluate_natural_reasoning.py \
    --prediction_dir "${MODEL_DIR}/predictions" \
    --benchmarks ${NATURAL_REASONING_BENCHMARKS}
fi
