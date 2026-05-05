#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/root/autodl-tmp/kuaishou-rerank-multidomain"
LOG_DIR="$PROJECT_ROOT/logs"
RUN_TS=$(date +%Y%m%d_%H%M%S)
SUITE_LOG="$LOG_DIR/formal_full_train_eval_suite_${RUN_TS}.log"

mkdir -p "$LOG_DIR"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate kuaishou-rerank-multidomain
export PYTHONPATH="$PROJECT_ROOT"

set_cpu_threads() {
  export OMP_NUM_THREADS=24
  export OPENBLAS_NUM_THREADS=24
  export MKL_NUM_THREADS=24
}

set_gpu_threads() {
  export OMP_NUM_THREADS=12
  export OPENBLAS_NUM_THREADS=12
  export MKL_NUM_THREADS=12
}

run_job() {
  local script_path="$1"
  local cfg_path="$2"
  local tag="$3"
  local profile="$4"
  local run_log="$LOG_DIR/${tag}_${RUN_TS}.log"
  if [ "$profile" = "cpu" ]; then
    set_cpu_threads
  else
    set_gpu_threads
  fi
  echo "[RUN] $tag" | tee -a "$SUITE_LOG"
  echo "[RUN] thread_profile=$profile OMP_NUM_THREADS=$OMP_NUM_THREADS OPENBLAS_NUM_THREADS=$OPENBLAS_NUM_THREADS MKL_NUM_THREADS=$MKL_NUM_THREADS" | tee -a "$SUITE_LOG"
  python "$PROJECT_ROOT/$script_path" --config "$PROJECT_ROOT/$cfg_path" --log-file "$run_log" 2>&1 | tee -a "$SUITE_LOG"
  echo "[DONE] $tag" | tee -a "$SUITE_LOG"
}

{
  echo "[SUITE] formal full-train internal-eval rerun start: $RUN_TS"
  echo "[SUITE] project root: $PROJECT_ROOT"
  echo "[SUITE] policy: full train log + time-based 20% eval + preprocessing/cache kept + no checkpoint chain"

  run_job "src/train_baseline.py" "configs/v1_baseline_full_train_eval.yaml" "v1_baseline_full_train_eval" "cpu"
  run_job "src/train_v2_sequence.py" "configs/v2_sequence_full_train_eval.yaml" "v2_sequence_full_train_eval" "cpu"
  run_job "src/train_v3_ads_torch.py" "configs/v3_ads_full_train_eval.yaml" "v3_ads_full_train_eval" "gpu"
  run_job "src/train_v4_transformer_ads_torch.py" "configs/v4_transformer_ads_full_train_eval.yaml" "v4_transformer_ads_full_train_eval" "gpu"
  run_job "src/train_v5_mbcnet_ads_torch.py" "configs/v5_mbcnet_ads_full_train_eval.yaml" "v5_mbcnet_ads_full_train_eval" "gpu"
  run_job "src/train_v6_multimodal_simtier_torch.py" "configs/v6_multimodal_simtier_full_train_eval.yaml" "v6_multimodal_simtier_full_train_eval" "gpu"

  echo "[SUITE] formal full-train internal-eval rerun finished"
} | tee -a "$SUITE_LOG"
