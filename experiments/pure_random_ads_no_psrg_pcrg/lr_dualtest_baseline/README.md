# Pure Random LR Dual-Test Baseline

该实验在 `pure_random_ads_no_psrg_pcrg` 目录下新增一个 **LR-only** 基线，数据口径与当前主线双测试配置一致。

## 数据口径

- `train_logs`: `log_standard_4_08_to_4_21_pure.csv`
- `valid`: 从 train logs 内按 `time_ms` 切分（`test_size=0.2`）
- `standard_test`: `log_standard_4_22_to_5_08_pure.csv`
- `random_test`: `log_random_4_22_to_5_08_pure.csv`

## 特征工程

- 复用共享 `KuaiRandDataLoader` 读取与特征列配置。
- 复用 baseline 的 tabular 管线：
  - dense: median impute + standardize
  - categorical: most-frequent impute + one-hot

## 运行

```bash
python experiments/pure_random_ads_no_psrg_pcrg/lr_dualtest_baseline/train.py \
  --config experiments/pure_random_ads_no_psrg_pcrg/lr_dualtest_baseline/config.yaml \
  --log-file logs/pure_random_lr_dualtest_baseline.log
```

## 输出

- 指标: `outputs/pure_random_lr_dualtest_baseline_metrics.json`
- 日志: `logs/pure_random_lr_dualtest_baseline.log`
