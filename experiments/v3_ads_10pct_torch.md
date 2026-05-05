# V3 ADS 风格序列模型（固定 10%，PyTorch）

## 版本信息

- **版本名**: V3 ADS 风格序列模型（固定 10%，PyTorch）
- **数据集**: 与 V1/V2 完全一致的固定子集 `data/processed/kuairand_10pct_fixed`
- **目标**: `is_click`
- **训练脚本**: `src/train_v3_ads_torch.py`
- **配置文件**: `configs/v3_ads_full_train_eval.yaml`
- **设备**: `cuda` (`NVIDIA GeForce RTX 4090 D`)

## 模型结构说明（PyTorch 实现）

1. **PSRG（可学习）**
   - `domain embedding + context stats` 经过 MLP，输出实例级 `gamma/beta`。
   - 对历史 item embedding 做动态重映射：`hist_emb * gamma + beta`。
2. **PCRG（可学习）**
   - 通过可学习 query matrix + domain scale，为候选 item 生成多 query。
   - 对历史行为做 query-specific attention，抽取多兴趣交互特征。
3. **特征拼接**
   - `base(tabular: dense+TE-cat+hash/svd)` + `seq_stats` + `ADS features`。
   - 经过 MLP head 预测 CTR。

## 训练配置

- `max_seq_len=30`
- `item_emb_dim=32`, `psrg_hidden_dim=48`, `pcrg_num_queries=4`
- `hidden_units=[384, 192, 96]`
- `batch_size=2048`, `max_epochs=8`, `early_stop_patience=2`
- `learning_rate=8e-4`, `weight_decay=1e-4`

## 实验结果

- **运行时间**: `2026-03-30 00:27:56`
- **样本规模**: `train=404478, eval=101120, valid=665706`
- **特征维度**: `122`（dense=21, categorical=13, sequence_stat=7, ads_feature=17, sequence_embedding=64）
- **词表规模**: `item_vocab=831365`, `domain_vocab=16`
- **总耗时**: `177.95s`

### Eval 指标

- **AUC**: `0.7855121569134459`
- **GAUC**: `0.6834702844037157`
- **LogLoss**: `0.5373911079846032`

### Valid 指标

- **AUC**: `0.7817075397190518`
- **GAUC**: `0.6842992067733489`
- **LogLoss**: `0.5417198406790612`

## 对比 V2 Sequence (Fixed 10%, Optimized)

- Eval AUC: `0.7887019 -> 0.7855122` (**-0.0032**)
- Eval GAUC: `0.6891654 -> 0.6834703` (**-0.0057**)
- Eval LogLoss: `0.5334559 -> 0.5373911` (**+0.0039**, worse)
- Valid AUC: `0.7841327 -> 0.7817075` (**-0.0024**)
- Valid GAUC: `0.6881165 -> 0.6842992` (**-0.0038**)
- Valid LogLoss: `0.5387073 -> 0.5417198` (**+0.0030**, worse)

## 调参记录（同一数据口径）

- 保留版本：`v3_ads_full_train_eval.yaml`
- 当前最佳（也是唯一保留）: Valid AUC/GAUC/LogLoss = `0.7817 / 0.6843 / 0.5417`

结论：当前 V3 PyTorch 版本已作为后续 V4/V5/V6 的起点版本保留。

## 输出文件

- 指标文件: `outputs/v3_ads_10pct_torch_metrics.json`
- 训练日志: `logs/train_v3_ads_10pct_torch.log`
- 后台脚本: `scripts/run_nohup_train_v3_ads_torch.sh`

## 当前正式划分说明

- 训练：`standard 4_08~4_21 + standard 4_22~4_30`
- 验证：`standard 5_01~5_08`，用于 early stopping / 调参
- 测试：`random 4_22~5_08`，仅用于最终无偏评估
