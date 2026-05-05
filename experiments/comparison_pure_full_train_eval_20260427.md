# KuaiRand-Pure 全版本正式重跑对比（2026-04-27）

## 评估口径

- 数据集：`data/raw/KuaiRand-Pure/data`
- 划分方式：按时间排序后切分，最近 `20%` 作为 `eval`
- 训练策略：V1→V6 全部从 scratch 独立训练（不使用 checkpoint chain）
- 工程策略：保留统一预处理与缓存；ADS 家族共享 train-only sequence/hash/SVD 特征缓存

## 版本汇总

| 版本 | 运行标识 | Eval AUC | Eval GAUC | Eval LogLoss | 指标来源 |
| --- | --- | ---: | ---: | ---: | --- |
| V1 Baseline | `v1_baseline_full_train_eval` | 0.7040 | 0.6403 | 0.6177 | `outputs/v1_baseline_10pct_metrics.json` |
| V2 Sequence | `v2_sequence_full_train_eval` | 0.7771 | 0.6274 | 0.5606 | `outputs/v2_sequence_10pct_metrics.json` |
| V3 ADS Torch | `v3_ads_full_train_eval` | 0.7769 | 0.6272 | 0.5621 | `outputs/v3_ads_10pct_torch_metrics.json` |
| V4 Transformer ADS | `v4_transformer_ads_full_train_eval` | 0.7771 | 0.6266 | 0.5611 | `outputs/v4_transformer_ads_10pct_torch_metrics.json` |
| V5 MBCNet ADS | `v5_mbcnet_ads_full_train_eval` | 0.7791 | 0.6311 | 0.5586 | `outputs/v5_mbcnet_ads_10pct_torch_metrics.json` |
| V6 Multimodal SimTier | `v6_multimodal_simtier_full_train_eval` | 0.7792 | 0.6349 | 0.5587 | `outputs/v6_multimodal_simtier_10pct_torch_metrics.json` |

## 相邻版本 GAUC 变化

- V1 -> V2：`0.6403 -> 0.6274`（**-0.0129**）
- V2 -> V3：`0.6274 -> 0.6272`（**-0.0002**）
- V3 -> V4：`0.6272 -> 0.6266`（**-0.0006**）
- V4 -> V5：`0.6266 -> 0.6311`（**+0.0045**）
- V5 -> V6：`0.6311 -> 0.6349`（**+0.0039**）

## 本轮结论

- **AUC 最优**：`V6`（`0.779197`）。
- **GAUC 最优**：`V1`（`0.640302`）。
- **LogLoss 最优（越低越好）**：`V5`（`0.558568`），`V6` 次优（`0.558747`）。
- 深度模型链路中，`V5/V6` 在 AUC 与 LogLoss 上领先；但在 GAUC 维度仍未超过 `V1`。
- 建议下一轮将 `GAUC` 作为主优化目标，重点排查用户级别分布漂移与 loss/采样策略对用户分组表现的影响。
