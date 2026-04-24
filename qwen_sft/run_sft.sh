#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="/home/ma-user/anaconda3/envs/pytorch_2_7_1/bin/python"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_PROJECT="${WANDB_PROJECT:-qwen2.5VL_SFT}"
export WANDB_DIR="${WANDB_DIR:-/home/ma-user/work/qwen_sft/output_improved/wandb}"
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"

exec "$PYTHON_BIN" main.py