# V5 MBCNet 风格多分支交叉 + ADS（固定 10%，PyTorch）

## 版本信息

- **版本名称**: V5 MBCNet 风格多分支交叉 + ADS
- **数据集**: `data/processed/kuairand_10pct_fixed`（固定 10%）
- **目标**: `is_click`
- **训练脚本**: `src/train_v5_mbcnet_ads_torch.py`
- **配置文件**: `configs/v5_mbcnet_ads_full_train_eval.yaml`

## 主要改动（相对 V4）

1. 引入 **分组交叉分支**（group branches）增强特征字段记忆能力。
2. 引入 **低秩交叉分支**（low-rank cross）建模显式特征交叉。
3. 保留 **深度分支**（deep branch）建模隐式高阶交互，并在 fusion 层组合三分支输出。

## 实验结果（保留最佳：base）

- **运行时间**: `2026-03-30 10:57:55`
- **样本规模**: `train=404478, eval=101120, valid=665706`
- **特征维度**: `122`
- **总耗时**: `216.34s`

### Eval 指标

- AUC: `0.7872790157668847`
- GAUC: `0.6849527345110684`
- LogLoss: `0.536839369651353`

### Valid 指标

- AUC: `0.7822391906583799`
- GAUC: `0.684411990465316`
- LogLoss: `0.5526636354840492`

## 对比 V4

- Valid AUC: `0.7820797 -> 0.7822392` (**+0.0002**)
- Valid GAUC: `0.6844616 -> 0.6844120` (**-0.0000**)
- Valid LogLoss: `0.5419767 -> 0.5526636` (**+0.0107**, 变差)

## 调整过程（最多 3 次内）

- fix1 / fix2 均未超过 base（已删除，仅保留最佳版本）。

## 成功点与不足

- 成功点：Eval 指标有提升，分支结构具备潜力。
- 不足：Valid LogLoss 明显变差，泛化稳定性不足。

## 输出文件

- `outputs/v5_mbcnet_ads_10pct_torch_metrics.json`
- `logs/train_v5_mbcnet_ads_torch.log`
- `scripts/run_nohup_train_v5_mbcnet_ads.sh`

## 当前正式划分说明

- 训练：`standard 4_08~4_21 + standard 4_22~4_30`
- 验证：`standard 5_01~5_08`，用于 early stopping / 调参
- 测试：`random 4_22~5_08`，仅用于最终无偏评估
