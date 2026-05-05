#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/root/autodl-tmp/kuaishou-rerank-multidomain
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"

RUN_TS=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/train_v6_multimodal_simtier_${RUN_TS}.log"
STDOUT_LOG="$LOG_DIR/train_v6_multimodal_simtier_${RUN_TS}.stdout.log"
PID_FILE="$LOG_DIR/train_v6_multimodal_simtier_${RUN_TS}.pid"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate kuaishou-rerank-multidomain
export PYTHONPATH="$PROJECT_ROOT"
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8

nohup python "$PROJECT_ROOT/src/train_v6_multimodal_simtier_torch.py" \
  --config "$PROJECT_ROOT/configs/v6_multimodal_simtier_full_train_eval.yaml" \
  --log-file "$LOG_FILE" \
  > "$STDOUT_LOG" 2>&1 &

PID=$!
echo "$PID" > "$PID_FILE"

echo "[NOHUP] train_v6_multimodal_simtier started"
echo "[NOHUP] pid: $PID"
echo "[NOHUP] log: $LOG_FILE"
echo "[NOHUP] stdout log: $STDOUT_LOG"
echo "[NOHUP] pid file: $PID_FILE"
