# 模型版本说明（V1-V6）

本文档面向 GitHub 阅读者，概览本项目从 V1 到 V6 的模型演进路径、核心模块和代码入口。更详细的实验结果请查看 `experiments/` 目录。

README 主结果采用 KuaiRand-1K 固定 10% 口径。在该口径下，V2 序列模型取得最高 Valid GAUC；V3~V6 主要体现结构探索，尤其 V6 相比 V5 在 GAUC 上有稳定提升，但尚未超过强序列基线。

## 总体演进路线

| 版本 | 模型定位 | 关键增量 | 代码入口 |
| --- | --- | --- | --- |
| V1 | 表格基线 | 静态 dense/categorical 特征 + Logistic Regression | `src/train_baseline.py` |
| V2 | 序列特征基线 | 用户历史序列统计 + Hash/SVD 序列文本 embedding + MLP | `src/train_v2_sequence.py` |
| V3 | ADS 风格兴趣建模 | item/domain embedding、PSRG、PCRG、target-aware attention | `src/train_v3_ads_torch.py` |
| V4 | Transformer-ADS | 在 V3 上加入 Transformer 序列兴趣编码与 target attention | `src/train_v4_transformer_ads_torch.py` |
| V5 | MBCNet 风格多分支融合 | 在 V4 上加入 cross/group/deep 三分支融合头 | `src/train_v5_mbcnet_ads_torch.py` |
| V6 | 多模态语义相似度建模 | 在 V5 上加入 item 多模态语义矩阵与 SimTier 风格相似度分支 | `src/train_v6_multimodal_simtier_torch.py` |

## KuaiRand-1K / Fixed 10% 结果概览

| 版本 | 核心结构 | Valid AUC | Valid GAUC | Valid LogLoss |
| --- | --- | ---: | ---: | ---: |
| V1 | LR + 表格特征 | 0.7173 | 0.6552 | 0.6295 |
| V2 | 序列统计 + Hash/SVD + MLP | **0.7841** | **0.6881** | **0.5387** |
| V3 | ADS-style PSRG/PCRG | 0.7817 | 0.6843 | 0.5417 |
| V4 | Transformer ADS | 0.7821 | 0.6845 | 0.5420 |
| V5 | MBCNet-style ADS | 0.7822 | 0.6844 | 0.5527 |
| V6 | Multimodal SimTier-style | 0.7820 | 0.6864 | 0.5518 |

从结果看，V2 的历史序列统计和 Hash/SVD 序列表征是最有效的收益来源。V6 的价值在于证明 item 语义相似度分支能改善 V5 的 GAUC，但复杂结构仍需要更强的训练策略和融合方式才能超过 V2。

## V1：Logistic Regression 表格基线

**目标**：建立稳定、可复现的离线 CTR 训练与评估闭环。

**输入特征**：

- **Dense 特征**：用户数值特征、视频统计特征、播放/互动统计等。
- **Categorical 特征**：用户活跃度、视频类型、上传类型、`tab` 场景域等。

**模型结构**：

```text
raw logs + user/item features
  -> preprocess dense/categorical
  -> LogisticRegression
  -> click probability
```

**价值**：

- **工程闭环**：验证数据加载、特征拼接、训练、评估和指标落盘。
- **对照基线**：为后续序列模型和深度模型提供可比较起点。

## V2：Sequence Hash + SVD + MLP

**目标**：引入用户历史行为序列，提升对兴趣迁移和上下文偏好的刻画能力。

**关键特征**：

- **序列统计**：历史长度、历史点击率、同域匹配比例、时间间隔等。
- **序列文本 token**：将当前场景、当前视频、历史视频、历史场景、历史点击等编码为 token。
- **Hash/SVD embedding**：使用 `HashingVectorizer` 转稀疏向量，再用 `TruncatedSVD` 压缩为稠密序列 embedding。

**模型结构**：

```text
base tabular features
+ sequence stats
+ sequence Hash/SVD embedding
  -> MLPClassifier
  -> click probability
```

**价值**：

- **最大幅度收益来源**：历史行为序列是推荐重排场景中最重要的信息之一。
- **轻量可复现**：无需端到端序列网络，也能捕获较强行为信号。

## V3：ADS 风格 PyTorch 模型

**目标**：从离线序列特征升级为可学习的神经兴趣交互结构。

**核心模块**：

- **Item/Domain Embedding**：为当前 item、当前 domain 和历史 item 建立可学习表示。
- **PSRG 风格重映射**：根据当前 item/domain 生成个性化参数，对历史序列表示做重映射。
- **PCRG 风格多 query 注意力**：构造 shared/private query，从历史行为中抽取多兴趣表示。
- **MLP Head**：拼接基础特征、序列统计和兴趣表示后输出 logit。

**输入张量**：

```text
base_feat
seq_stats
cur_item_idx
cur_domain_idx
hist_item_idx
hist_click
hist_mask
```

**模型结构**：

```text
base features + sequence tensors
  -> item/domain embedding
  -> PSRG remap history
  -> PCRG interest attention
  -> MLP head
  -> logit
```

## V4：Transformer-ADS

**目标**：增强历史序列内部上下文建模，并强化候选 item 相关兴趣抽取。

**相对 V3 的新增内容**：

- **Transformer Encoder**：对重映射后的历史序列做上下文编码。
- **Target-aware Multi-head Attention**：用当前 item 表示作为 query，从历史序列中抽取候选相关兴趣。
- **Interest Refinement FFN**：对兴趣表示进一步非线性变换。

**模型结构**：

```text
V3 features
+ Transformer sequence interest
+ target-aware interest
  -> extended final_input
  -> prediction head
```

## V5：MBCNet 风格多分支融合

**目标**：在 V4 的兴趣表示基础上增强显式/隐式特征交叉能力。

**三条分支**：

- **Cross Branch**：低秩显式交叉，类似 CrossNet 的低秩版本。
- **Group Branch**：将输入维度均匀分组，每组通过小 MLP 学习局部交互。
- **Deep Branch**：标准深层 MLP，学习隐式高阶非线性交互。

**融合方式**：

```text
V4 final_input
  -> cross branch
  -> group branch
  -> deep branch
  -> concat
  -> fusion MLP
  -> logit
```

**与原 MBCNet 论文的关系**：

当前实现是 MBCNet 思想的工程化简化版，重点复用“多分支合作建模”的结构思想；未完整实现论文中的 expert-defined EFGC 分组、branch co-teaching 和 moderate differentiation 损失。

## V6：Multimodal SimTier

**目标**：利用 item 多模态/文本侧信息，建模当前 item 与用户历史 item 的语义相似关系。

**多模态矩阵构造**：

- 从 item 相关字段中构造文本 token，例如 `tag`、`music_id`、`music_type`、`video_type`、`upload_type`。
- 使用 `HashingVectorizer` 得到稀疏表示。
- 使用 `TruncatedSVD` 压缩成 item 级语义向量矩阵。
- 将矩阵加载为 `nn.Embedding`，可配置冻结或训练。

**SimTier 风格分支**：

```text
current item multimodal vector
history item multimodal vectors
  -> cosine similarity
  -> masked softmax attention
  -> semantic user interest vector
  -> concat(cur, user, abs gap, sim mean, sim max)
  -> MLP fusion
  -> mm_feat
```

**最终融合**：

```text
V4 final_input + mm_feat
  -> V5 MBC head
  -> logit
```

## 共享训练与评估

PyTorch 版本共享训练流程主要位于：

- `src/training/ads_runner.py`
- `src/training/feature_blocks.py`
- `src/training/metrics.py`

统一输出指标：

- **AUC**：全局二分类区分能力。
- **GAUC**：按用户分组加权的排序指标，更贴近推荐排序目标。
- **LogLoss**：概率校准和分类损失指标。

## 推荐阅读代码顺序

1. `src/train_v6_multimodal_simtier_torch.py`
2. `src/models/v6_multimodal_simtier.py`
3. `src/models/v5_mbcnet_ads.py`
4. `src/models/v4_transformer_ads.py`
5. `src/models/v3_ads.py`
6. `src/training/ads_runner.py`
7. `src/training/feature_blocks.py`
