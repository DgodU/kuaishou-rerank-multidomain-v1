# LR Dual-Test Baseline 对比记录

## 实验目标

在 `pure_random_ads_no_psrg_pcrg` 目录下新增一个仅使用 LR 的基线实验，复用共享特征工程，并对齐双测试口径。

## 口径

- `train/valid`: `log_standard_4_08_to_4_21_pure.csv` 内按时间切分
- `standard_test`: `log_standard_4_22_to_5_08_pure.csv`
- `random_test`: `log_random_4_22_to_5_08_pure.csv`

## 运行配置

- 配置文件: `experiments/pure_random_ads_no_psrg_pcrg/lr_dualtest_baseline/config.yaml`
- 训练脚本: `experiments/pure_random_ads_no_psrg_pcrg/lr_dualtest_baseline/train.py`
- 模型: Logistic Regression（tabular baseline）

## 结果汇总

| 版本 | Valid AUC | Valid GAUC | Valid LogLoss | Standard Test AUC | Standard Test GAUC | Standard Test LogLoss | Random Test AUC | Random Test GAUC | Random Test LogLoss | 指标来源 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| LR Dual-Test Baseline | 0.7040 | 0.6402 | 0.6178 | 0.6976 | 0.6445 | 0.6304 | 0.5619 | 0.5459 | 0.7266 | `outputs/pure_random_lr_dualtest_baseline_metrics.json` |
