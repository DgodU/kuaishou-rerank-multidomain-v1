#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/root/autodl-tmp/kuaishou-rerank-multidomain
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"

RUN_TS=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/analyze_data_nohup_${RUN_TS}.log"
PID_FILE="$LOG_DIR/analyze_data_nohup_${RUN_TS}.pid"
STDOUT_LOG="$LOG_DIR/analyze_data_nohup_${RUN_TS}.stdout.log"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate kuaishou-rerank-multidomain
export PYTHONPATH="$PROJECT_ROOT"

nohup python "$PROJECT_ROOT/src/analyze_dataset.py" \
  --config "$PROJECT_ROOT/configs/baseline.yaml" \
  --log-file "$LOG_FILE" \
  > "$STDOUT_LOG" 2>&1 &

PID=$!
echo "$PID" > "$PID_FILE"

echo "[NOHUP] analyze_data started"
echo "[NOHUP] pid: $PID"
echo "[NOHUP] log: $LOG_FILE"
echo "[NOHUP] stdout log: $STDOUT_LOG"
echo "[NOHUP] pid file: $PID_FILE"
