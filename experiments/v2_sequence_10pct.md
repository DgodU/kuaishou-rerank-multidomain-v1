# V2 序列模型（固定 10% 数据集，优化版）

## 版本信息

- **版本名**: V2 序列模型（固定 10%，优化版）
- **数据集**: 与 V1 完全一致的固定子集 `data/processed/kuairand_10pct_fixed`
- **目标**: `is_click`
- **模型**: 序列 Hash Embedding + MLP

## 优化点（相对上一版 V2）

1. 保留 `user_id + time_ms` 历史序列构建与 `tab` domain/context 输入。
2. 类别特征改为 **目标编码**（替代简单序号编码）。
3. 数值特征标准化（`StandardScaler`）。
4. 序列间隔特征 `recency_gap` 采用 `log1p` 缩放。
5. 序列 embedding 容量提升：`hash_dim=4096`, `svd_dim=64`。
6. 训练超参增强：更深网络、更大 `max_iter`、更稳 early stopping。

## 训练配置

- 配置文件: `configs/v2_sequence_full_train_eval.yaml`
- 样本规模与 V1 完全一致（固定数据文件，不再重采样）

## 实验结果

- **运行时间**: `2026-03-29 18:56:30`
- **样本规模**: `train=404478, eval=101120, valid=665706`
- **特征维度**: `105`（dense=21, categorical=13, sequence_stat=7, sequence_embedding=64）

### Eval 指标

- **AUC**: `0.7887019379504325`
- **GAUC**: `0.6891654493895497`
- **LogLoss**: `0.5334558581121455`

### Valid 指标

- **AUC**: `0.7841327337074299`
- **GAUC**: `0.6881164545753656`
- **LogLoss**: `0.5387073070111765`

## 对比 V1 Baseline（同一固定数据集）

- Valid AUC: `0.7173 -> 0.7841` (**+0.0669**)
- Valid GAUC: `0.6552 -> 0.6881` (**+0.0329**)
- Valid LogLoss: `0.6295 -> 0.5387` (**-0.0908**, lower is better)

## 输出文件

- 指标文件: `outputs/v2_sequence_10pct_metrics.json`
- 训练日志: `logs/train_v2_10pct.log`
