# V1~V6 在严格 25% 数据集上的版本演进

## 范围说明

- 数据集：`data/processed/kuairand_25pct_fixed`
- 数据来源：完整原始语料 `data/raw/KuaiRand-Pure/data`
- 数据规模：train `1,263,996`，valid `1,664,265`
- 保留规则：每个版本按 **Valid GAUC** 保留最佳变体

## 保留版本时间线

| 版本 | 保留变体 | 关键模型/特征改动 | Eval (AUC/GAUC/LogLoss) | Valid (AUC/GAUC/LogLoss) |
| --- | --- | --- | --- | --- |
| V1 | `v1_baseline_25pct` | LR baseline with static user/item/context features | 0.7192 / 0.6530 / 0.6163 | 0.7172 / 0.6551 / 0.6295 |
| V2 | `v2_sequence_25pct` | Add sequence stats + hash/SVD sequence embedding + MLP | 0.7980 / 0.7072 / 0.5241 | 0.7931 / 0.7051 / 0.5347 |
| V3 | `v3_ads_25pct_ab1_single_query` | ADS-style PyTorch branch with simplified single-query setup | 0.7910 / 0.6951 / 0.5314 | 0.7877 / 0.6952 / 0.5348 |
| V4 | `v4_transformer_ads_25pct_ab1_shallow` | Transformer-ADS with shallow attention encoder | 0.7928 / 0.6973 / 0.5295 | 0.7890 / 0.6963 / 0.5336 |
| V5 | `v5_mbcnet_ads_25pct_ab2_single_group` | MBCNet-style grouped-cross architecture (single-group variant) | 0.7922 / 0.6979 / 0.5383 | 0.7882 / 0.6977 / 0.5564 |
| V6 | `v6_multimodal_simtier_25pct_ab3_low_mm_dim` | SimTier-style multimodal interest branch with lower MM dim | 0.7934 / 0.6992 / 0.5303 | 0.7888 / 0.6980 / 0.5489 |

## 相比上一版本的指标变化（Valid）

| 版本迁移 | AUC 变化 | GAUC 变化 | LogLoss 变化 |
| --- | ---: | ---: | ---: |
| V1 -> V2 | +0.0759 | +0.0500 | -0.0949 |
| V2 -> V3 | -0.0055 | -0.0098 | +0.0001 |
| V3 -> V4 | +0.0013 | +0.0011 | -0.0012 |
| V4 -> V5 | -0.0007 | +0.0014 | +0.0228 |
| V5 -> V6 | +0.0006 | +0.0003 | -0.0075 |

## 总结

- 最大提升来自 **V1 -> V2**，核心原因是引入了序列感知表示。
- 在 V3~V6 的深层版本中，GAUC 在 V3 回退后逐步恢复。
- 严格 25% 数据集上的全局最优仍然是 **V2**，其 Valid GAUC 为 `0.7051`。
- 后续版本虽然不断增强结构复杂度，但在当前数据规模下仍未超过 V2。
