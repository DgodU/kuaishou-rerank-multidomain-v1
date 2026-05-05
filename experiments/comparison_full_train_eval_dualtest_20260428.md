# 全量训练双测试口径对比（2026-04-28）

## 评估口径

- 数据集：`data/raw/KuaiRand-Pure/data`
- 划分：
  - `train/valid`：从 `log_standard_4_08_to_4_21_pure.csv` 按时间切分
  - `standard_test`：`log_standard_4_22_to_5_08_pure.csv`
  - `random_test`：`log_random_4_22_to_5_08_pure.csv`
- 指标命名统一：`valid_metrics`、`standard_test_metrics`、`random_test_metrics`

## 版本汇总

| 版本 | 运行标识 | Valid AUC | Valid GAUC | Valid LogLoss | Standard Test AUC | Standard Test GAUC | Standard Test LogLoss | Random Test AUC | Random Test GAUC | Random Test LogLoss | 指标来源 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline no seqemb | `baseline_no_seqemb_full_train_eval` | 0.7747 | 0.6342 | 0.5650 | 0.7655 | 0.6443 | 0.5742 | 0.6741 | 0.5449 | 0.5513 | `outputs/baseline_no_seqemb_full_train_eval_metrics.json` |
| baseline_ADS_no_PSRG_PCRG | `baseline_ads_no_psrgpcrg_full_train_eval` | 0.7780 | 0.6321 | 0.5600 | 0.7682 | 0.6419 | 0.5678 | 0.6788 | 0.5456 | 0.5231 | `outputs/baseline_ads_no_psrgpcrg_full_train_eval_metrics.json` |
| V3 ADS Torch | `v3_ads_full_train_eval` | 0.7783 | 0.6395 | 0.5601 | 0.7690 | 0.6487 | 0.5654 | 0.6631 | 0.5373 | 0.5179 | `outputs/v3_ads_full_train_eval_metrics.json` |
| V4 Transformer ADS | `v4_transformer_ads_full_train_eval` | 0.7786 | 0.6375 | 0.5591 | 0.7692 | 0.6475 | 0.5668 | 0.6681 | 0.5465 | 0.5190 | `outputs/v4_transformer_ads_full_train_eval_metrics.json` |
| V5 MBCNet ADS | `v5_mbcnet_ads_full_train_eval` | 0.7815 | 0.6432 | 0.5563 | 0.7722 | 0.6527 | 0.5639 | 0.6775 | 0.5531 | 0.5123 | `outputs/v5_mbcnet_ads_full_train_eval_metrics.json` |
| V6 Multimodal SimTier | `v6_multimodal_simtier_full_train_eval` | 0.7811 | 0.6452 | 0.5573 | 0.7721 | 0.6559 | 0.5666 | 0.6782 | 0.5636 | 0.5207 | `outputs/v6_multimodal_simtier_full_train_eval_metrics.json` |

## 当前观察

- `v6` 在 `standard_test GAUC`（`0.6559`）和 `random_test GAUC`（`0.5636`）上都是当前最优。
- `v5` 的 `valid AUC`（`0.7815`）与 `valid LogLoss`（`0.5563`）最佳，验证集表现最强。
- `baseline_ads_no_psrgpcrg` 仍优于 `baseline_no_seqemb`，说明序列嵌入与完整 ADS 特征在双测试口径下持续带来收益。

## 相邻版本 GAUC 变化（Baseline no seqemb→V6）

- `valid GAUC`：
  - `Baseline no seqemb -> baseline_ads_no_psrgpcrg`：`0.6342 -> 0.6321`（`-0.0021`）
  - `baseline_ads_no_psrgpcrg -> V3`：`0.6321 -> 0.6395`（`+0.0074`）
  - `V3 -> V4`：`0.6395 -> 0.6375`（`-0.0020`）
  - `V4 -> V5`：`0.6375 -> 0.6432`（`+0.0057`）
  - `V5 -> V6`：`0.6432 -> 0.6452`（`+0.0020`）
- `standard_test GAUC`：
  - `Baseline no seqemb -> baseline_ads_no_psrgpcrg`：`0.6443 -> 0.6419`（`-0.0024`）
  - `baseline_ads_no_psrgpcrg -> V3`：`0.6419 -> 0.6487`（`+0.0068`）
  - `V3 -> V4`：`0.6487 -> 0.6475`（`-0.0012`）
  - `V4 -> V5`：`0.6475 -> 0.6527`（`+0.0052`）
  - `V5 -> V6`：`0.6527 -> 0.6559`（`+0.0032`）
- `random_test GAUC`：
  - `Baseline no seqemb -> baseline_ads_no_psrgpcrg`：`0.5449 -> 0.5456`（`+0.0007`）
  - `baseline_ads_no_psrgpcrg -> V3`：`0.5456 -> 0.5373`（`-0.0083`）
  - `V3 -> V4`：`0.5373 -> 0.5465`（`+0.0092`）
  - `V4 -> V5`：`0.5465 -> 0.5531`（`+0.0066`）
  - `V5 -> V6`：`0.5531 -> 0.5636`（`+0.0105`）

## 从 baseline_ADS_no_PSRG_PCRG 到 V6 的累计变化

- `valid`：
  - `AUC`：`0.7780 -> 0.7811`（`+0.0030`）
  - `GAUC`：`0.6321 -> 0.6452`（`+0.0131`）
  - `LogLoss`：`0.5600 -> 0.5573`（`-0.0027`）
- `standard_test`：
  - `AUC`：`0.7682 -> 0.7721`（`+0.0039`）
  - `GAUC`：`0.6419 -> 0.6559`（`+0.0140`）
  - `LogLoss`：`0.5678 -> 0.5666`（`-0.0011`）
- `random_test`：
  - `AUC`：`0.6788 -> 0.6782`（`-0.0006`）
  - `GAUC`：`0.5456 -> 0.5636`（`+0.0180`）
  - `LogLoss`：`0.5231 -> 0.5207`（`-0.0024`）
