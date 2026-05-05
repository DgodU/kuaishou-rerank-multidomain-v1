# DIN Dual-Test Baseline

该实验在 `experiments/din_dualtest_baseline` 下提供一个标准 DIN 基线，使用与当前主线一致的双测试口径。

## 数据口径

- `train_logs`: `log_standard_4_08_to_4_21_pure.csv`
- `valid`: 从 train 按 `time_ms` 切分（`test_size=0.2`）
- `standard_test`: `log_standard_4_22_to_5_08_pure.csv`
- `random_test`: `log_random_4_22_to_5_08_pure.csv`

## 特征工程

- 复用共享预处理：`prepare_tabular_features`
- 复用序列构建：`build_sequence_tensors`
- 复用序列文本稠密化：`HashingVectorizer + TruncatedSVD`
- DIN 结构：target-aware attention over historical item sequence

## 运行

```bash
python experiments/din_dualtest_baseline/train.py \
  --config experiments/din_dualtest_baseline/config.yaml \
  --log-file logs/train_din_dualtest_baseline.log
```

## 输出

- 指标: `outputs/din_dualtest_baseline_metrics.json`
- checkpoint: `checkpoints/din_dualtest_baseline.pt`
- 日志: `logs/train_din_dualtest_baseline.log`
