# V6 多模态 SimTier 风格语义兴趣模型（固定 10%，PyTorch）

## 版本信息

- **版本名**: V6 多模态 SimTier 风格模型
- **数据集**: `data/processed/kuairand_10pct_fixed`（固定 10%）
- **目标**: `is_click`
- **训练脚本**: `src/train_v6_multimodal_simtier_torch.py`
- **配置文件**: `configs/v6_multimodal_simtier_full_train_eval.yaml`（正式实验使用）

## 主要改动（相对 V5）

1. 依据 item 多模态字段（`tag/music_id/music_type/video_type/upload_type`）构建语义向量矩阵。
2. 引入 SimTier 风格的 **目标历史语义注意力**，生成用户多模态兴趣表示。
3. 将多模态兴趣分支融合进 MBCNet-ADS 主体。

## 实验结果（保留最佳）

- **运行时间**: `2026-03-30 11:16:17`
- **样本规模**: `train=404478, eval=101120, valid=665706`
- **特征维度**: `122`
- **总耗时**: `260.2s`

### Eval 指标

- AUC: `0.787819361606404`
- GAUC: `0.68709944864986`
- LogLoss: `0.5343911794583979`

### Valid 指标

- AUC: `0.7819967550765713`
- GAUC: `0.6864436845251919`
- LogLoss: `0.5518070544407793`

## 对比 V5

- Valid AUC: `0.7822392 -> 0.7819968` (**-0.0002**)
- Valid GAUC: `0.6844120 -> 0.6864437` (**+0.0020**)
- Valid LogLoss: `0.5526636 -> 0.5518071` (**-0.0009**, 改善)

## 调整过程（最多 3 次内）

- base 版本多模态权重偏大，收敛偏不稳。
- fix1 通过降低 multimodal scale、冻结多模态 embedding，并用 cosine+warmup 稳定训练，得到当前最佳。
- 非最佳中间版本已删除，仅保留最佳版本。

## 成功点与不足

- 成功点：相对 V5，GAUC 提升 +0.20%，符合多模态语义兴趣融合预期。
- 不足：仍未超过 V2 的 GAUC 0.6881，后续需继续优化多模态对主干的耦合方式。

## 输出文件

- `outputs/v6_multimodal_simtier_10pct_torch_metrics.json`
- `logs/train_v6_multimodal_simtier_torch.log`
- `scripts/run_nohup_train_v6_multimodal_simtier.sh`

## 当前正式划分说明

- 训练：`standard 4_08~4_21 + standard 4_22~4_30`
- 验证：`standard 5_01~5_08`，用于 early stopping / 调参
- 测试：`random 4_22~5_08`，仅用于最终无偏评估
