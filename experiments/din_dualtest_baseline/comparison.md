# DIN Dual-Test Baseline 对比记录

## 口径

- `train/valid`: `log_standard_4_08_to_4_21_pure.csv` 内按时间切分
- `standard_test`: `log_standard_4_22_to_5_08_pure.csv`
- `random_test`: `log_random_4_22_to_5_08_pure.csv`

## 运行配置

- 配置文件: `experiments/din_dualtest_baseline/config.yaml`
- 训练脚本: `experiments/din_dualtest_baseline/train.py`
- 模型: DIN (target-aware history attention)

## 结果汇总

| 版本 | Valid AUC | Valid GAUC | Valid LogLoss | Standard Test AUC | Standard Test GAUC | Standard Test LogLoss | Random Test AUC | Random Test GAUC | Random Test LogLoss | 指标来源 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| DIN Dual-Test Baseline | 0.779577 | 0.644950 | 0.558587 | 0.769122 | 0.649126 | 0.566081 | 0.669644 | 0.544236 | 0.517193 | `outputs/din_dualtest_baseline_metrics.json` |
