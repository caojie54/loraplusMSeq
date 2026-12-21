#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}

METHOD=${METHOD:-lora}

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

BASE_MODEL_PATH=${BASE_MODEL_PATH:-google/gemma-3-1b-pt}
DATASET_PATH=${DATASET_PATH:-/data/user/cj/projects/CoMoL/datasets/codealpaca20k}
EVAL_DATA_PATH=${EVAL_DATA_PATH:-/data/user/cj/projects/CoMoL/datasets/eval_code}

MODEL_TAG=${BASE_MODEL_PATH%/}
MODEL_TAG=${MODEL_TAG##*/}
MODEL_TAG=${MODEL_TAG,,}

OUTPUT_ROOT=${OUTPUT_ROOT:-/data/user/cj/data2/experiments/loraplusMSeq/outputs/codealpaca20k/${MODEL_TAG}}
RANK=${RANK:-32}
LORA_LR=${LORA_LR:-1e-4}
MODULE_LR=${MODULE_LR:-1e-5}
LORA_DROPOUT=${LORA_DROPOUT:-0.0}
SEED=${SEED:-0}
COMP_RATIO=${COMP_RATIO:-0.026095}
SELECTION_INTERVAL=${SELECTION_INTERVAL:-50}
ALPHA_SCORE=${ALPHA_SCORE:-lora_effective_update_pressure}
ALPHA_CANDIDATE_RATIO=${ALPHA_CANDIDATE_RATIO:-0}
ALPHA_SAMPLING_TEMPERATURE=${ALPHA_SAMPLING_TEMPERATURE:-1.0}
ALPHA_UNIFORM_MIX=${ALPHA_UNIFORM_MIX:-0.1}
ALPHA_SCORE_GAMMA=${ALPHA_SCORE_GAMMA:-1.0}
ALPHA_GROUP_NORM=${ALPHA_GROUP_NORM:-none}
LORA_OPTIMIZER_RESET_STRATEGY=${LORA_OPTIMIZER_RESET_STRATEGY:-keep}
LORA_OPTIMIZER_DTYPE=${LORA_OPTIMIZER_DTYPE:-bf16}
MODULE_OPTIMIZER_DTYPE=${MODULE_OPTIMIZER_DTYPE:-fp32}
MODULE_GRADIENT_MODE=${MODULE_GRADIENT_MODE:-full}
RESIDUAL_RTOL=${RESIDUAL_RTOL:-1e-4}
MODULE_OPTIMIZER_STATE_STRATEGY=${MODULE_OPTIMIZER_STATE_STRATEGY:-reset_offload}

if [[ "${METHOD}" == "lora" ]]; then
  NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-2}
  SAVE_MERGED_MODEL=${SAVE_MERGED_MODEL:-false}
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

RUN_NAME=${RUN_NAME:-${MODEL_TAG}-seq-${METHOD_DESC}-qkvogateupdown-rank${RANK}-codealpaca20k-epoch${NUM_TRAIN_EPOCHS}-ratio${COMP_RATIO}-block${SELECTION_INTERVAL}-loralr${LORA_LR}-modulelr${MODULE_LR}-seed${SEED}}
EVAL_AFTER_TRAIN=${EVAL_AFTER_TRAIN:-1}

MAX_LENGTH=${MAX_LENGTH:-512}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-2}
WARMUP_STEPS=${WARMUP_STEPS:-50}
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-false}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-4}
MAX_TRAIN_SAMPLES=${MAX_TRAIN_SAMPLES:-0}
MAX_EVAL_SAMPLES=${MAX_EVAL_SAMPLES:-0}
TEST_MAX_NEW_TOKENS=${TEST_MAX_NEW_TOKENS:-512}
TEST_BATCH_SIZE=${TEST_BATCH_SIZE:-48}
TEST_NUM_RETURN_SEQUENCES=${TEST_NUM_RETURN_SEQUENCES:-10}
MODEL_DIR="${OUTPUT_ROOT}/${RUN_NAME}"

REQUIRED_FREE_GB=${REQUIRED_FREE_GB:-75}
source scripts/select_free_gpu.sh

python train.py \
    --model_path="${BASE_MODEL_PATH}" \
    --data_path="${DATASET_PATH}" \
    --method="${METHOD}" \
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
    --dataloader_num_workers="${DATALOADER_NUM_WORKERS}" \
    --max_train_samples="${MAX_TRAIN_SAMPLES}" \
    --max_eval_samples="${MAX_EVAL_SAMPLES}" \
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
  python test_code10.py \
    --model_path="${MODEL_DIR}" \
    --data_path="${EVAL_DATA_PATH}" \
    --max_new_tokens="${TEST_MAX_NEW_TOKENS}" \
    --batch_size="${TEST_BATCH_SIZE}" \
    --num_return_sequences="${TEST_NUM_RETURN_SEQUENCES}"

  python evaluate_code.py \
    --predict_file "${MODEL_DIR}/predictions/humaneval_responses.jsonl"
fi
