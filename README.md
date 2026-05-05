# KuaiRand Multi-Domain Reranking

基于 KuaiRand-Pure 数据集的多域短视频推荐重排项目，目标是围绕 CTR 预估任务构建一套从浅层基线到序列建模、跨域兴趣建模、多分支特征交叉和多模态语义建模的可复现实验体系。

本仓库重点关注：

- **多域场景建模**：使用 `tab` 等场景域信息刻画不同推荐入口下的分布差异。
- **用户历史序列建模**：基于 `user_id + time_ms` 构造用户历史行为序列。
- **模型版本演进**：从 V1 到 V6 逐步加入序列、ADS、Transformer、MBCNet 风格结构和多模态语义分支。
- **实验可追踪**：统一维护配置、训练脚本、指标文件和实验文档。

## 项目亮点

- **完整离线训练链路**：覆盖数据加载、特征处理、训练、评估、指标落盘和日志记录。
- **统一评估指标**：主要使用 `AUC`、`GAUC`、`LogLoss`，其中 `GAUC` 作为推荐排序更关注的用户分组指标。
- **多版本模型对比**：维护 V1~V6 的版本演进、消融实验和双测试口径结果。
- **工程化训练框架**：PyTorch 版本共享 `ADS` 家族训练 runner，支持缓存、checkpoint chain、AMP 和早停。

## 模型版本

| 版本 | 简述 | 入口 |
| --- | --- | --- |
| V1 | Logistic Regression 表格基线 | `src/train_baseline.py` |
| V2 | 序列统计 + Hash/SVD 序列 embedding + MLP | `src/train_v2_sequence.py` |
| V3 | ADS 风格 PSRG/PCRG 兴趣建模 | `src/train_v3_ads_torch.py` |
| V4 | 在 V3 上加入 Transformer 兴趣编码 | `src/train_v4_transformer_ads_torch.py` |
| V5 | 在 V4 上加入 MBCNet 风格多分支融合头 | `src/train_v5_mbcnet_ads_torch.py` |
| V6 | 在 V5 上加入 item 多模态语义相似度分支 | `src/train_v6_multimodal_simtier_torch.py` |

更详细的结构说明见：

- `docs/MODELS.md`
- `experiments/version_design_summary.md`

## 最新实验摘要

在全量训练双测试口径中，V6 在 `standard_test GAUC` 和 `random_test GAUC` 上取得当前最好结果。

| 版本 | Valid GAUC | Standard Test GAUC | Random Test GAUC |
| --- | ---: | ---: | ---: |
| Baseline no seqemb | 0.6342 | 0.6443 | 0.5449 |
| baseline ADS no PSRG/PCRG | 0.6321 | 0.6419 | 0.5456 |
| V3 ADS Torch | 0.6395 | 0.6487 | 0.5373 |
| V4 Transformer ADS | 0.6375 | 0.6475 | 0.5465 |
| V5 MBCNet ADS | 0.6432 | 0.6527 | 0.5531 |
| V6 Multimodal SimTier | **0.6452** | **0.6559** | **0.5636** |

完整结果见：

- `experiments/comparison_full_train_eval_dualtest_20260428.md`
- `experiments/comparison.md`

## 数据集

本项目使用 KuaiRand-Pure 数据。由于数据集文件较大且受原数据集分发协议约束，仓库不直接提交原始数据、处理后数据、训练日志或模型权重。

推荐本地数据目录结构：

```text
data/
└── raw/
    └── KuaiRand-Pure/
        └── data/
            ├── log_standard_4_08_to_4_21_pure.csv
            ├── log_standard_4_22_to_5_08_pure.csv
            ├── log_random_4_22_to_5_08_pure.csv
            ├── user_features_pure.csv
            ├── video_features_basic_pure.csv
            └── video_features_statistic_pure.csv
```

详细数据说明见：

- `docs/DATA.md`

## 目录结构

```text
kuaishou-rerank-multidomain/
├── configs/                 # 训练配置
├── docs/                    # GitHub 发布用说明文档
├── experiments/             # 实验记录、版本对比、消融报告
├── scripts/                 # 常用启动脚本
├── src/
│   ├── data/                # 数据加载
│   ├── models/              # V3~V6 PyTorch 模型
│   ├── training/            # 共享训练、特征、指标逻辑
│   └── utils/               # 配置、日志、缓存、checkpoint 工具
├── changelog.md             # 变更记录
├── question.md              # 项目问题与解决方案沉淀
├── requirements.txt
└── README.md
```

本地运行产生的 `data/`、`outputs/`、`logs/`、`checkpoints/`、`nohup.out` 等默认由 `.gitignore` 忽略。

## 环境准备

建议使用 Python 3.10+，并按 `requirements.txt` 安装依赖。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果使用 Conda：

```bash
conda create -n kuaishou-rerank-multidomain python=3.10 -y
conda activate kuaishou-rerank-multidomain
pip install -r requirements.txt
```

## 配置路径

当前配置文件中的 `data.root_dir`、`output.metrics_path` 和 `output.log_dir` 需要按本地环境调整。

示例：

```yaml
data:
  root_dir: data/raw/KuaiRand-Pure/data

output:
  metrics_path: outputs/v6_multimodal_simtier_full_train_eval_metrics.json
  log_dir: logs
```

## 快速开始

设置项目路径：

```bash
export PYTHONPATH="$(pwd)"
```

运行数据分析：

```bash
python src/analyze_dataset.py --config configs/baseline.yaml
```

运行 V1：

```bash
python src/train_baseline.py --config configs/v1_baseline_full_train_eval.yaml
```

运行 V2：

```bash
python src/train_v2_sequence.py --config configs/v2_sequence_full_train_eval.yaml
```

运行 V6：

```bash
python src/train_v6_multimodal_simtier_torch.py --config configs/v6_multimodal_simtier_full_train_eval.yaml
```

更多复现说明见：

- `docs/REPRODUCIBILITY.md`

## 实验文档导航

建议按下面顺序阅读：

1. `experiments/README.md`
2. `experiments/comparison.md`
3. `experiments/comparison_full_train_eval_dualtest_20260428.md`
4. `experiments/version_design_summary.md`
5. `experiments/ablation_25pct_all_versions.md`

## 代码阅读入口

- **V1 基线**：`src/train_baseline.py`
- **V2 序列模型**：`src/train_v2_sequence.py`
- **ADS 家族共享训练流程**：`src/training/ads_runner.py`
- **共享特征处理**：`src/training/feature_blocks.py`
- **V3 模型基座**：`src/models/v3_ads.py`
- **V4 增量**：`src/models/v4_transformer_ads.py`
- **V5 增量**：`src/models/v5_mbcnet_ads.py`
- **V6 增量**：`src/models/v6_multimodal_simtier.py`

## 注意事项

- **数据不随仓库发布**：请自行下载并放置 KuaiRand-Pure 数据。
- **配置需本地化**：首次运行前请检查 YAML 中的数据路径和输出路径。
- **GPU 可选但推荐**：V3~V6 为 PyTorch 模型，大规模训练建议使用 CUDA。
- **结果依赖运行口径**：不同数据比例、切分方式、随机种子和硬件环境可能导致指标波动。

## License

当前仓库尚未选择开源协议。上传 GitHub 前建议根据你的发布目的补充 `LICENSE` 文件。
