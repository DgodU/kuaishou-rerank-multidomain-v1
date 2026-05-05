#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT=/root/autodl-tmp/kuaishou-rerank-multidomain
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"
RUN_TS=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/train_baseline_${RUN_TS}.log"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate kuaishou-rerank-multidomain
export PYTHONPATH="$PROJECT_ROOT"
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8

echo "[RUN] train baseline foreground"
echo "[RUN] log file: $LOG_FILE"

python "$PROJECT_ROOT/src/train_baseline.py" \
  --config "$PROJECT_ROOT/configs/baseline.yaml" \
  --log-file "$LOG_FILE"
