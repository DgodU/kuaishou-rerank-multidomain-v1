# 复现指南

本文档说明如何在本地环境中准备数据、安装依赖、修改配置并运行主要实验。

## 1. 环境要求

推荐环境：

- **Python**：3.10+
- **OS**：Linux
- **GPU**：V3~V6 推荐使用 CUDA GPU；V1/V2 可在 CPU 上运行
- **内存/磁盘**：全量训练和 SVD 特征构造会占用较多内存与磁盘缓存

安装依赖：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

或者使用 Conda：

```bash
conda create -n kuaishou-rerank-multidomain python=3.10 -y
conda activate kuaishou-rerank-multidomain
pip install -r requirements.txt
```

## 2. 准备数据

README 主结果来自 KuaiRand-1K 固定 10% 历史实验，相关指标已整理在 `experiments/comparison.md`。如果你要在当前仓库中重新运行现有配置，默认配置更多对应后续 KuaiRand-Pure 全量/双测试实验，需要自行下载对应数据。

### KuaiRand-1K / Fixed 10% 主结果

历史固定 10% 实验使用的处理后目录为：

```text
data/processed/kuairand_10pct_fixed/
```

该目录不随仓库发布。若要精确复现 README 主表，需要准备与历史实验一致的固定 10% 数据文件和对应配置。

### KuaiRand-Pure 补充实验

后续全量训练与双测试配置推荐按以下结构放置 KuaiRand-Pure 数据：

```text
data/raw/KuaiRand-Pure/data/
├── log_standard_4_08_to_4_21_pure.csv
├── log_standard_4_22_to_5_08_pure.csv
├── log_random_4_22_to_5_08_pure.csv
├── user_features_pure.csv
├── video_features_basic_pure.csv
└── video_features_statistic_pure.csv
```

如果你使用其他路径，请修改配置文件中的 `data.root_dir`。

## 3. 设置项目路径

在项目根目录执行：

```bash
export PYTHONPATH="$(pwd)"
```

## 4. 修改配置路径

当前配置位于 `configs/`。首次运行前建议检查以下字段。README 主结果和 Pure 补充实验的数据目录可能不同，请先确认你要复现哪一种口径。

```yaml
data:
  root_dir: data/raw/KuaiRand-Pure/data

output:
  metrics_path: outputs/v6_multimodal_simtier_full_train_eval_metrics.json
  log_dir: logs
```

如果你的设备没有 GPU，可以将 PyTorch 配置中的 `training.device` 改为 `cpu`，同时适当减小 `batch_size`。

## 5. 运行数据分析

```bash
python src/analyze_dataset.py --config configs/baseline.yaml
```

## 6. 运行单版本训练

### V1 Baseline

```bash
python src/train_baseline.py --config configs/v1_baseline_full_train_eval.yaml
```

### V2 Sequence

```bash
python src/train_v2_sequence.py --config configs/v2_sequence_full_train_eval.yaml
```

### V3 ADS

```bash
python src/train_v3_ads_torch.py --config configs/v3_ads_full_train_eval.yaml
```

### V4 Transformer ADS

```bash
python src/train_v4_transformer_ads_torch.py --config configs/v4_transformer_ads_full_train_eval.yaml
```

### V5 MBCNet ADS

```bash
python src/train_v5_mbcnet_ads_torch.py --config configs/v5_mbcnet_ads_full_train_eval.yaml
```

### V6 Multimodal SimTier

```bash
python src/train_v6_multimodal_simtier_torch.py --config configs/v6_multimodal_simtier_full_train_eval.yaml
```

## 7. 批量运行实验

仓库包含若干历史运行脚本，位于 `scripts/`。其中部分脚本可能包含本机绝对路径或历史配置名，迁移到新机器时请先检查：

- `PROJECT_ROOT`
- Conda 初始化路径
- 配置文件名是否存在
- 日志与输出路径

推荐优先使用单版本命令复现，确认环境可用后再改造批量脚本。

## 8. 输出文件

默认输出目录：

```text
outputs/       # metrics json 等结果文件
logs/          # 训练日志
checkpoints/   # PyTorch checkpoint
data/          # 原始数据、处理后数据或缓存
```

这些目录通常不建议提交到 GitHub。

## 9. 当前主要结果口径

当前 README 引用的主要结果来自：

```text
experiments/comparison.md
```

评估口径：

- **数据口径**：KuaiRand-1K / Fixed 10%。
- **主指标**：Valid GAUC。
- **当前最优**：V2 Sequence，Valid GAUC `0.6881`。
- **结构观察**：V6 相比 V5 在 GAUC 上有提升，但没有超过 V2 强序列基线。

Pure 全量训练和 standard/random 双测试结果是补充实验，记录在：

```text
experiments/comparison_full_train_eval_dualtest_20260428.md
experiments/comparison_pure_full_train_eval_20260427.md
```

## 10. 常见问题

### 找不到数据文件

检查 `data.root_dir` 是否指向包含 CSV 文件的目录。

### `ModuleNotFoundError: No module named 'src'`

在项目根目录执行：

```bash
export PYTHONPATH="$(pwd)"
```

### CUDA 显存不足

可以尝试：

- 降低 `training.batch_size`
- 降低 `training.eval_batch_size`
- 关闭或降低 `sequence.max_seq_len`
- 将 `training.device` 改为 `cpu` 进行小规模验证

### 指标无法完全复现

可能原因包括：

- 数据路径或数据版本不同
- 训练/测试口径不同
- 随机种子、硬件和 PyTorch/CUDA 版本差异
- 是否启用缓存或 checkpoint warm start

请优先对齐配置文件、数据切分和依赖版本。
