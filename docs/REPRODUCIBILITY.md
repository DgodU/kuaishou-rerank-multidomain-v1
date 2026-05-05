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

请自行下载 KuaiRand-Pure 数据，并按以下结构放置：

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

当前配置位于 `configs/`。首次运行前建议检查以下字段：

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
experiments/comparison_full_train_eval_dualtest_20260428.md
```

评估口径：

- **Valid**：训练日志内部按时间切分。
- **Standard Test**：`log_standard_4_22_to_5_08_pure.csv`。
- **Random Test**：`log_random_4_22_to_5_08_pure.csv`。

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
