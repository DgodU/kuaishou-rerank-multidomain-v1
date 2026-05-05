#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT=/root/autodl-tmp/kuaishou-rerank-multidomain
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"
RUN_TS=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/analyze_data_${RUN_TS}.log"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate kuaishou-rerank-multidomain
export PYTHONPATH="$PROJECT_ROOT"

echo "[RUN] analyze data foreground"
echo "[RUN] log file: $LOG_FILE"

python "$PROJECT_ROOT/src/analyze_dataset.py" \
  --config "$PROJECT_ROOT/configs/baseline.yaml" \
  --log-file "$LOG_FILE"
