#!/bin/bash
# Safe MAE Stage 1b production run script
# Uses batch_size=16 to fit 16GB VRAM (production config requires 32, but OOMs)
# Sets critical CUDA env vars to prevent WSL2 crashes

set -e

PROJECT_DIR="/mnt/d/AI_Project/cardiac_ecg_diagnosis"
CONFIG="$PROJECT_DIR/configs/production_mae_rerun_safe.yaml"
VENV="/home/test/.venvs/work_ecg"
LOG="$PROJECT_DIR/outputs_production/stage1b_training.log"

# Critical CUDA safety settings
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"
export OMP_NUM_THREADS="2"
export CUDA_VISIBLE_DEVICES="0"

mkdir -p "$PROJECT_DIR/checkpoints_production"
mkdir -p "$PROJECT_DIR/outputs_production"

echo "=============================================="
echo "Starting MAE Stage 1b (safe production run)"
echo "Model: 768dim/12enc/8dec, bs=16"
echo "Date: $(date)"
echo "Config: $CONFIG"
echo "Log: $LOG"
echo "=============================================="

source "$VENV/bin/activate"
cd "$PROJECT_DIR"

python train.py \
  --config "$CONFIG" \
  --ecg_strategy mae \
  --stage pretrain 2>&1 | tee "$LOG"

echo ""
echo "=============================================="
echo "MAE Stage 1b completed at $(date)"
echo "=============================================="
