# V4 Transformer 兴趣融合 + ADS（固定 10%，PyTorch）

## 版本信息

- **版本名**: V4 Transformer 兴趣融合 + ADS
- **数据集**: `data/processed/kuairand_10pct_fixed`（固定 10%）
- **目标**: `is_click`
- **训练脚本**: `src/train_v4_transformer_ads_torch.py`
- **配置文件**: `configs/v4_transformer_ads_full_train_eval.yaml`

## 主要改动（相对 V3）

1. 在 ADS(PCRG/PSRG) 序列表示上增加 **Transformer Self-Attention**，用于强化历史兴趣上下文。
2. 增加 **Target-Attention**（候选 item + domain 作为 query）提取候选相关兴趣。
3. 增加 **Interest FFN**，对目标兴趣向量进行高维非线性提取。

## 实验结果

- **运行时间**: `2026-03-30 10:53:13`
- **样本规模**: `train=404478, eval=101120, valid=665706`
- **特征维度**: `122`
- **总耗时**: `183.74s`

### Eval 指标

- AUC: `0.7850698508409617`
- GAUC: `0.6823257940021881`
- LogLoss: `0.538089984423453`

### Valid 指标

- AUC: `0.7820797035871979`
- GAUC: `0.6844615531016409`
- LogLoss: `0.5419766986899928`

## 对比 V3 ADS PyTorch

- Valid AUC: `0.7817075 -> 0.7820797` (**+0.0004**)
- Valid GAUC: `0.6842992 -> 0.6844616` (**+0.0002**)
- Valid LogLoss: `0.5417198 -> 0.5419767` (**+0.0003**, 略差)

## 成功点与不足

- 成功点：Transformer 兴趣融合带来小幅 GAUC/AUC 提升，符合预期方向。
- 不足：LogLoss 无改善，收益较小。

## 输出文件

- `outputs/v4_transformer_ads_10pct_torch_metrics.json`
- `logs/train_v4_transformer_ads_10pct_torch.log`
- `scripts/run_nohup_train_v4_transformer_ads.sh`

## 当前正式划分说明

- 训练：`standard 4_08~4_21 + standard 4_22~4_30`
- 验证：`standard 5_01~5_08`，用于 early stopping / 调参
- 测试：`random 4_22~5_08`，仅用于最终无偏评估
