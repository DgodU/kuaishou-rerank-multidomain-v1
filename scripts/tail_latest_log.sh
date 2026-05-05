#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/root/autodl-tmp/kuaishou-rerank-multidomain
LOG_DIR="$PROJECT_ROOT/logs"

if [ ! -d "$LOG_DIR" ]; then
  echo "No logs directory: $LOG_DIR"
  exit 1
fi

LATEST_LOG=$(ls -t "$LOG_DIR"/*.log 2>/dev/null | head -n 1 || true)
if [ -z "$LATEST_LOG" ]; then
  echo "No .log files under $LOG_DIR"
  exit 1
fi

echo "[TAIL] latest log: $LATEST_LOG"
tail -n 100 "$LATEST_LOG"
