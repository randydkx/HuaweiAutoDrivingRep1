#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Trajectory-focused full-parameter launcher.
# Defaults are chosen to keep full tuning numerically stable and make free-running
# trajectory failures visible early.

# 用traj数据首先进行微调

export TASK_NAME="${TASK_NAME:-traj}"
export TRAIN_JSONL_PATH="${TRAIN_JSONL_PATH:-/home/ma-user/work/data/navsim_traj_85k.train.jsonl}"
export TRAIN_SPLIT_PATH="${TRAIN_SPLIT_PATH:-/home/ma-user/work/data/navsim_traj_85k.train.jsonl}"
export EVAL_SPLIT_PATH="${EVAL_SPLIT_PATH:-/home/ma-user/work/data/navsim_traj_85k.eval.jsonl}"

# task_eval already uses the official eval split above, so disable the extra transfer target by default.
export TRAJECTORY_EVAL_JSONL_PATH="${TRAJECTORY_EVAL_JSONL_PATH:-}"
export TRAJECTORY_EVAL_SOURCE_PATH="${TRAJECTORY_EVAL_SOURCE_PATH:-}"
export MIXING_RATIO="${MIXING_RATIO:-}"
export TRAIN_TRAJ_FIRST_STEPS="${TRAIN_TRAJ_FIRST_STEPS:-0}"

export OUTPUT_DIR="${OUTPUT_DIR:-/cache/output/qwen_traj_only}"
export TUNER_TYPE="${TUNER_TYPE:-}"
export USE_FSDP="${USE_FSDP:-false}"
export FREEZE_VISION="${FREEZE_VISION:-false}"

# Conservative full-tune defaults.
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-2}"
export PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-2}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
export LEARNING_RATE="${LEARNING_RATE:-5e-6}"
export MAX_STEPS="${MAX_STEPS:-3000}"
export EPOCHS="${EPOCHS:-1}"
export MAX_LENGTH="${MAX_LENGTH:-4000}"

# Save and evaluate early so format collapse is visible quickly.
export LOGGING_STEPS="${LOGGING_STEPS:-10}"
export EVAL_STEPS="${EVAL_STEPS:-50}"
export SAVE_STEPS="${SAVE_STEPS:-100}"
export SAVE_STRATEGY="${SAVE_STRATEGY:-steps}"
export STEP_GENERATION_MAX_SAMPLES="${STEP_GENERATION_MAX_SAMPLES:-16}"
export STEP_GENERATION_MAX_NEW_TOKENS="${STEP_GENERATION_MAX_NEW_TOKENS:-256}"
export TRAIN_GENERATION_EVAL_MAX_SAMPLES="${TRAIN_GENERATION_EVAL_MAX_SAMPLES:-8}"
export MAX_EVALUATION_EXAMPLES="${MAX_EVALUATION_EXAMPLES:-171}"

export REPORT_TO="${REPORT_TO:-wandb}"
export WANDB_MODE="${WANDB_MODE:-online}"
export AUTO_RESUME="${AUTO_RESUME:-false}"
export MASTER_PORT="${MASTER_PORT:-29531}"

echo "=== Full parameter trajectory launcher ==="
echo "task=$TASK_NAME output=$OUTPUT_DIR train=$TRAIN_SPLIT_PATH eval=$EVAL_SPLIT_PATH devices=$ASCEND_RT_VISIBLE_DEVICES"
echo "bs=$PER_DEVICE_TRAIN_BATCH_SIZE x grad_acc=$GRADIENT_ACCUMULATION_STEPS lr=$LEARNING_RATE max_steps=$MAX_STEPS max_length=$MAX_LENGTH"
echo "train_generation_eval_max_samples=$TRAIN_GENERATION_EVAL_MAX_SAMPLES step_generation_max_samples=$STEP_GENERATION_MAX_SAMPLES"

exec "$SCRIPT_DIR/run_swift.sh"