#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/root/autodl-tmp/kuaishou-rerank-multidomain"
LOG_DIR="$PROJECT_ROOT/logs"
RUN_TS=$(date +%Y%m%d_%H%M%S)
SUITE_LOG="$LOG_DIR/strict25pct_suite_${RUN_TS}.log"

mkdir -p "$LOG_DIR"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate kuaishou-rerank-multidomain
export PYTHONPATH="$PROJECT_ROOT"
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8

run_job() {
  local script_path="$1"
  local cfg_path="$2"
  local tag="$3"
  local run_log="$LOG_DIR/${tag}_${RUN_TS}.log"
  echo "[RUN] $tag" | tee -a "$SUITE_LOG"
  python "$PROJECT_ROOT/$script_path" --config "$PROJECT_ROOT/$cfg_path" --log-file "$run_log" 2>&1 | tee -a "$SUITE_LOG"
  echo "[DONE] $tag" | tee -a "$SUITE_LOG"
}

{
  echo "[SUITE] strict full-corpus 25% rerun start: $RUN_TS"
  echo "[SUITE] project root: $PROJECT_ROOT"

  # Baselines
  run_job "src/train_baseline.py" "configs/v1_baseline_25pct.yaml" "v1_baseline_25pct"
  run_job "src/train_v2_sequence.py" "configs/v2_sequence_25pct.yaml" "v2_sequence_25pct"
  run_job "src/train_v3_ads_torch.py" "configs/v3_ads_25pct_torch.yaml" "v3_ads_25pct_torch"
  run_job "src/train_v4_transformer_ads_torch.py" "configs/v4_transformer_ads_25pct_torch.yaml" "v4_transformer_ads_25pct_torch"
  run_job "src/train_v5_mbcnet_ads_torch.py" "configs/v5_mbcnet_ads_25pct_torch.yaml" "v5_mbcnet_ads_25pct_torch"
  run_job "src/train_v6_multimodal_simtier_torch.py" "configs/v6_multimodal_simtier_25pct_torch.yaml" "v6_multimodal_simtier_25pct_torch"

  # V2 ablations
  run_job "src/train_v2_sequence.py" "configs/v2_sequence_25pct_ab1_no_seqemb.yaml" "v2_sequence_25pct_ab1_no_seqemb"
  run_job "src/train_v2_sequence.py" "configs/v2_sequence_25pct_ab2_short_hist.yaml" "v2_sequence_25pct_ab2_short_hist"
  run_job "src/train_v2_sequence.py" "configs/v2_sequence_25pct_ab3_large_mlp.yaml" "v2_sequence_25pct_ab3_large_mlp"

  # V3 ablations
  run_job "src/train_v3_ads_torch.py" "configs/v3_ads_25pct_ab1_single_query.yaml" "v3_ads_25pct_ab1_single_query"
  run_job "src/train_v3_ads_torch.py" "configs/v3_ads_25pct_ab2_small_psrg.yaml" "v3_ads_25pct_ab2_small_psrg"
  run_job "src/train_v3_ads_torch.py" "configs/v3_ads_25pct_ab3_cosine_stable.yaml" "v3_ads_25pct_ab3_cosine_stable"

  # V4 ablations
  run_job "src/train_v4_transformer_ads_torch.py" "configs/v4_transformer_ads_25pct_ab1_shallow.yaml" "v4_transformer_ads_25pct_ab1_shallow"
  run_job "src/train_v4_transformer_ads_torch.py" "configs/v4_transformer_ads_25pct_ab2_higher_dropout.yaml" "v4_transformer_ads_25pct_ab2_higher_dropout"
  run_job "src/train_v4_transformer_ads_torch.py" "configs/v4_transformer_ads_25pct_ab3_cosine.yaml" "v4_transformer_ads_25pct_ab3_cosine"

  # V5 ablations
  run_job "src/train_v5_mbcnet_ads_torch.py" "configs/v5_mbcnet_ads_25pct_ab1_no_cross.yaml" "v5_mbcnet_ads_25pct_ab1_no_cross"
  run_job "src/train_v5_mbcnet_ads_torch.py" "configs/v5_mbcnet_ads_25pct_ab2_single_group.yaml" "v5_mbcnet_ads_25pct_ab2_single_group"
  run_job "src/train_v5_mbcnet_ads_torch.py" "configs/v5_mbcnet_ads_25pct_ab3_cosine.yaml" "v5_mbcnet_ads_25pct_ab3_cosine"

  # V6 ablations
  run_job "src/train_v6_multimodal_simtier_torch.py" "configs/v6_multimodal_simtier_25pct_ab1_no_mm.yaml" "v6_multimodal_simtier_25pct_ab1_no_mm"
  run_job "src/train_v6_multimodal_simtier_torch.py" "configs/v6_multimodal_simtier_25pct_ab2_trainable_mm.yaml" "v6_multimodal_simtier_25pct_ab2_trainable_mm"
  run_job "src/train_v6_multimodal_simtier_torch.py" "configs/v6_multimodal_simtier_25pct_ab3_low_mm_dim.yaml" "v6_multimodal_simtier_25pct_ab3_low_mm_dim"

  echo "[SUITE] strict full-corpus 25% rerun finished"
} | tee -a "$SUITE_LOG"
