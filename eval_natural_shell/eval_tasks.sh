CUDA_VISIBLE_DEVICES=0 \
  MODEL_DIR=/data/user/cj/data2/experiments/loraplusMSeq/outputs/natural-reasoning-20k/gemma-4-12b/gemma-4-12b-seq-alpha-effectivepressure-candidate0.01645-moduleoptdtype-fp32-qkvogateupdown-rank16-natural-reasoning-20k-epoch1-seed1-ratio0.0055-block50-loralr1e-4-modulelr1e-5 \
  bash eval_natural_shell/natural_reasoning_eval-sglang.sh

CUDA_VISIBLE_DEVICES=2 \
  MODEL_DIR=/data/user/cj/data2/experiments/loraplusMSeq/outputs/natural-reasoning-20k/gemma-4-12b/gemma-4-12b-seq-alpha-effectivepressure-candidate0.01645-moduleoptdtype-fp32-qkvogateupdown-rank16-natural-reasoning-20k-epoch1-seed2-ratio0.0055-block50-loralr1e-4-modulelr1e-5  \
  bash eval_natural_shell/natural_reasoning_eval-sglang.sh