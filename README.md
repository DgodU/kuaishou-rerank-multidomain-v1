# KuaiRand Multi-Domain Reranking

基于 KuaiRand-1K 短视频推荐数据的多域 CTR 预估与重排实验项目。项目从一个可复现的 Logistic Regression 表格基线出发，逐步引入用户历史序列、ADS 风格兴趣建模、Transformer 兴趣编码、MBCNet 风格多分支特征交叉，以及 V6 的多模态语义相似度分支。

本仓库更适合作为一个推荐系统离线实验项目阅读，重点展示：

- **多域推荐建模**：使用 `tab` 等场景域信息刻画不同推荐入口下的分布差异。
- **用户历史序列建模**：基于 `user_id + time_ms` 构造仅使用过去行为的历史序列。
- **模型版本演进**：维护 V1~V6 的结构递进、实验对比和消融结论。
- **工程化实验闭环**：覆盖数据加载、特征处理、训练、评估、指标落盘、缓存和 checkpoint 管理。

## 项目亮点

- **完整离线 CTR pipeline**：从原始日志、用户特征、视频特征到训练评估全链路打通。
- **统一评估指标**：主要使用 `AUC`、`GAUC`、`LogLoss`，其中 `GAUC` 更贴近推荐系统按用户分组的排序表现。
- **清晰版本迭代**：V1 建立基线，V2 证明序列行为收益，V3~V6 探索神经兴趣建模和多模态语义建模。
- **可读实验文档**：`experiments/` 中记录版本对比、25% 固定数据集消融、全量训练和双测试补充实验。

## 主实验结果（KuaiRand-1K / Fixed 10%）

当前 README 采用早期 KuaiRand-1K 固定 10% 实验作为项目主结果口径。该口径更适合展示模型从 V1 到 V6 的完整演进过程。

| 版本 | 核心结构 | Eval AUC | Eval GAUC | Valid AUC | Valid GAUC | Valid LogLoss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| V1 | LR + 表格特征 | 0.7199 | 0.6533 | 0.7173 | 0.6552 | 0.6295 |
| V2 | 序列统计 + Hash/SVD + MLP | **0.7887** | **0.6892** | **0.7841** | **0.6881** | **0.5387** |
| V3 | ADS-style PSRG/PCRG | 0.7855 | 0.6835 | 0.7817 | 0.6843 | 0.5417 |
| V4 | Transformer ADS | 0.7851 | 0.6823 | 0.7821 | 0.6845 | 0.5420 |
| V5 | MBCNet-style ADS | 0.7873 | 0.6850 | 0.7822 | 0.6844 | 0.5527 |
| V6 | Multimodal SimTier-style | 0.7878 | 0.6871 | 0.7820 | 0.6864 | 0.5518 |

主要结论：

- **V2 是当前 KuaiRand-1K 固定 10% 口径下的最优版本**：历史序列统计和 Hash/SVD 序列 embedding 带来最大收益。
- **V6 相比 V5 在 GAUC 上有稳定提升**：说明多模态语义相似度分支对排序指标有帮助。
- **复杂模型未必一定超过强序列基线**：V3~V6 提供了更丰富的结构探索，但仍需要进一步优化训练策略和特征融合方式。

完整结果见：

- `experiments/comparison.md`
- `experiments/v1_v6_25pct_evolution.md`
- `experiments/ablation_25pct_all_versions.md`

后续 KuaiRand-Pure 全量训练与 standard/random 双测试结果作为补充实验保留在：

- `experiments/comparison_full_train_eval_dualtest_20260428.md`
- `experiments/comparison_pure_full_train_eval_20260427.md`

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

## 数据集与实验口径

本项目文档中主要涉及两个阶段的数据口径：

| 口径 | 用途 | 主要文档 |
| --- | --- | --- |
| KuaiRand-1K / Fixed 10% | README 主结果、版本演进展示、V1~V6 对比 | `experiments/comparison.md` |
| KuaiRand-Pure / full train eval | 后续全量训练、standard/random 双测试补充实验 | `experiments/comparison_full_train_eval_dualtest_20260428.md` |

由于数据集文件较大且受原数据集分发协议约束，仓库不直接提交原始数据、处理后数据、训练日志或模型权重。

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
3. `experiments/version_design_summary.md`
4. `experiments/ablation_25pct_all_versions.md`
5. `experiments/comparison_full_train_eval_dualtest_20260428.md`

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

- **数据不随仓库发布**：请自行下载数据并按配置放置到本地。
- **配置需本地化**：首次运行前请检查 YAML 中的数据路径和输出路径。
- **结果口径需区分**：README 主表使用 KuaiRand-1K 固定 10% 结果，Pure 双测试结果属于补充实验。
- **GPU 可选但推荐**：V3~V6 为 PyTorch 模型，大规模训练建议使用 CUDA。

## License

当前仓库尚未选择开源协议。上传 GitHub 前建议根据你的发布目的补充 `LICENSE` 文件。
