# V1 基线（固定 10% 数据集）

## 版本信息

- **版本名**: V1 基线（固定 10%）
- **数据集**: 统一固定子集 `data/processed/kuairand_10pct_fixed`
- **模型**: 逻辑回归
- **目标**: `is_click`

## 数据说明（固定采样）

- 先从原始 train/valid 日志各自按 `frac=0.1, seed=42` 固定采样并落盘。
- 后续训练/测试直接读取固定文件，不再重新采样。
- 采样脚本: `src/prepare_fixed_subset.py`

## 训练配置

- 配置文件: `configs/v1_baseline_full_train_eval.yaml`
- 训练/评估划分: train 内部 `test_size=0.2`
- `class_weight=balanced`

## 实验结果

- **运行时间**: `2026-03-29 18:53:53`
- **样本规模**: `train=404478, eval=101120, valid=665706`

### Eval 指标

- **AUC**: `0.7199275499618795`
- **GAUC**: `0.6532554209603285`
- **LogLoss**: `0.615556474981571`

### Valid 指标

- **AUC**: `0.7172560714049667`
- **GAUC**: `0.6551819321345396`
- **LogLoss**: `0.629511530059251`

## 输出文件

- 指标文件: `outputs/v1_baseline_10pct_metrics.json`
- 训练日志: `logs/train_v1_10pct.log`
