# 快手多域重排序：版本设计总览（V1-V6）

## 1. 文档目标

本文是一份 V1-V6 模型版本的单文档设计总结。
重点覆盖每个版本“必须了解”的主流程：
- 数据集划分策略
- 特征选取与特征处理
- 向量化/编码路径
- 特征如何送入模型
- 模型结构与前向流程
- 损失函数与训练策略

本文有意省略实现层面的细枝末节。

---

## 2. 全版本共享的数据流程

### 2.1 数据来源与划分
- 数据根目录与文件名由各版本 `configs/v*_*.yaml` 配置。
- 训练日志与验证日志是离线拆分的两个文件：
  - `train_log`: `log_standard_4_08_to_4_21_pure.csv`
  - `valid_log`: `log_standard_4_22_to_5_08_pure.csv`
- 训练时会再对 train 做一次 `train/eval` 划分：按 `time_ms` 做时间顺序切分。

### 2.2 表构建
- Loader 会合并 3 类表：
  1. 交互日志表
  2. 用户特征表
  3. 物料基础/统计特征表
- 物料表先按日志中出现的 item_id 做分块过滤，再参与 merge。

### 2.3 通用评估指标
- 各版本统一输出：`AUC`、`GAUC`、`LogLoss`。
- GAUC 为按用户分组并加权后的 AUC。

---

## 3. 各版本设计说明

## V1 - Logistic Regression 基线

### 数据集划分
- 输入为合并后的 train/valid 表。
- 训练集内部再划分：train -> train_subframe + eval_subframe。

### 特征选取
- 使用配置里的 dense + categorical 特征列。
- 仅保留可用列与目标列。

### 特征处理与向量化
- Dense：中位数填充 + 标准化。
- Categorical：众数填充 + One-Hot 编码。
- 向量化由 `sklearn` 的 `ColumnTransformer` 管道完成。

### 模型输入
- `X = dense_cols + categorical_cols`。
- 输入是经管道转换后的表格特征矩阵。

### 模型结构与前向
- 模型：`LogisticRegression`。
- 前向打分：
  - 先做线性 logit
  - 在 `predict_proba` 中通过 sigmoid 转为概率。

### 损失 / 优化
- 使用 `sklearn` 内部的逻辑回归目标（`log loss`）。
- 支持 `class_weight` 做类别重加权。

### 核心结论
- 纯表格线性基线；无序列建模、无深度交互模块。

---

## V2 - Sequence Hash + SVD + MLP

### 数据集划分
- 与 V1 相同：外部 train/valid + 内部 train/eval。

### 特征选取
- 基础表格特征：dense + categorical + 关键字段（`user/item/domain/time`）。
- 序列上下文：按 `(user_id, time_ms)` 构造用户历史。

### 特征处理
- Dense：中位数填充 + `StandardScaler`。
- Categorical：目标编码（平滑均值编码）。
- 序列统计：7 维手工统计（历史长度、点击率、域匹配率、时间间隔等）。

### 向量化
- 序列文本 token（`cur_tab_*`、`h_vid_*` 等）
  -> `HashingVectorizer`
  -> 稀疏哈希空间。
- 哈希向量再经 `TruncatedSVD` 得到稠密序列 embedding。

### 模型输入
- 最终输入拼接为：
  - `base_tabular`
  - `seq_stats`
  - `seq_text_svd_embedding`

### 模型结构与前向
- 模型：`MLPClassifier`（多层感知机）。
- 前向：拼接特征 -> MLP 隐层 -> 输出点击概率。

### 损失 / 优化
- 使用 `MLPClassifier` 内部二分类目标（交叉熵风格）。
- 通过配置控制 early stopping（`early_stopping`、`n_iter_no_change`）。

### 核心结论
- 首次大幅升级：引入序列感知表示（统计特征 + 文本序列 embedding）。

---

## V3 - ADS 风格 PyTorch

### 数据集划分
- 与 V2 相同。

### 特征选取
- 保留 V2 的基础表格特征。
- 额外构建序列张量：
  - 当前 item/domain id
  - 历史 item id
  - 历史点击序列
  - 历史 mask
  - 序列统计特征

### 特征处理与向量化
- 基础表格处理与 V2 一致。
- 序列文本分支继续使用 Hash + SVD，并拼入 base 特征。
- 额外建立 item/domain 到 embedding index 的映射。

### 模型输入
- 自定义 `ADSDataset` 输出 mini-batch 字典：
  - `base_feat`, `seq_stats`
  - `cur_item_idx`, `cur_domain_idx`
  - `hist_item_idx`, `hist_click`, `hist_mask`
  - `label`, `user`

### 模型结构与前向
- 模型：`ADSStyleModel`，核心模块包括：
  1. item/domain embedding
  2. 基于上下文的 PSRG 式重映射（`gamma/beta`）
  3. PCRG 多 query 注意力交互
  4. 拼接后 MLP 预测头
- 前向输出：每条样本一个 logit。

### 损失 / 优化
- 支持：
  - `BCEWithLogitsLoss`
  - Focal Loss（`alpha`, `gamma`）
- 可选 `pos_weight` 处理类别不均衡。
- 优化器 `AdamW`；可选 cosine 调度；按 eval AUC 早停。

### 核心结论
- 从浅层序列特征升级到显式神经序列交互模块。

---

## V4 - Transformer-ADS

### 数据划分 / 特征基座
- 与 V3 的数据与特征构建流程一致。

### 新增思路
- 在重映射历史上增加 Transformer 兴趣编码：
  - `TransformerEncoder` 编码历史序列
  - target-aware `MultiheadAttention`
  - 兴趣 refinement FFN

### 向量化与输入
- 延续 V3 的输入路径（base + seq stats + hash/svd 序列文本 embedding + id 张量）。

### 模型结构与前向
- `V4TransformerADSModel`：
  1. 继承 V3 的 ADS 模块（PSRG + PCRG）
  2. 加入 Transformer 兴趣提取（`target_interest`, `refined_interest`）
  3. 拼接后 MLP 输出

### 损失 / 优化
- 与 V3 相同（BCE 或 focal）。
- 同样使用 AdamW + 可选调度 + 梯度裁剪。

### 核心结论
- 通过 Transformer 注意力增强序列依赖建模能力。

---

## V5 - MBCNet-ADS

### 数据划分 / 特征基座
- 数据与张量管线与 V4 一致。

### 新增思路
- 在 V4 表征上增加 MBCNet 风格多分支融合：
  1. Cross 分支（低秩参数显式特征交叉）
  2. Group 分支（分组子 MLP）
  3. Deep 分支（标准深层 MLP）
  4. Fusion 头进行多分支融合

### 向量化与输入
- 与 V4 一致（tabular + seq stats + hash/svd 序列文本 + 序列 id/张量）。

### 模型结构与前向
- `V5MBCNetADSModel`：
  - ADS + Transformer 兴趣 backbone
  - MBC 多分支交互/融合层
  - 最终输出 logit

### 损失 / 优化
- 与 V4 一致（BCE/focal + AdamW + 调度选项 + early stopping）。

### 核心结论
- 重点提升高阶特征交互表达能力。

---

## V6 - Multimodal SimTier

### 数据划分 / 特征基座
- 继承 V5 的划分与基础管线。

### 新增思路
- 增加面向 item 侧信息的多模态语义分支：
  - 构建 item 多模态文本（`tag`、`music_id`、`music_type` 等）
  - 用 Hash + SVD 生成 item 多模态 embedding 矩阵
  - 作为预训练 embedding 表加载
  - 计算当前 item 与历史 item 的多模态相似性注意力
  - 融合多模态兴趣特征并拼接进最终表示

### 向量化
- 共存两条向量化路径：
  1. 序列文本向量化（与 V2-V5 一致）：Hash + SVD
  2. item 多模态语义向量化：Hash + SVD -> item 语义矩阵

### 模型输入
- 输入张量形式与 V5 相同；多模态 item 向量在模型内部通过 item index 查表获得。

### 模型结构与前向
- `V6MultimodalSimTierModel`：
  1. V5 主干（ADS + Transformer + MBC）
  2. 多模态相似性层（当前 item vs 历史 item）
  3. 多模态融合特征拼接到最终输入
  4. 最终融合头输出 logit

### 损失 / 优化
- 与 V5 一样是可配置损失族。
- 当前版本配置通常使用 BCE + cosine 学习率调度 + 梯度裁剪。

### 核心结论
- 在行为序列建模之外，进一步补充语义侧兴趣建模。

---

## 4. 版本演进总结（设计视角）

- V1：线性表格基线。
- V2：序列感知手工特征 + 文本哈希 embedding + MLP。
- V3：ADS 风格神经用户兴趣交互。
- V4：Transformer 增强兴趣提取。
- V5：MBC 多分支高阶交互。
- V6：在 V5 上叠加多模态语义相似层。

建议阅读顺序：
1. 先读 V2（特征管线基础）。
2. 再读 V3/V4（序列交互设计）。
3. 最后读 V5/V6（交互架构与多模态扩展）。

---

## 5. 代码入口索引

- V1：`src/train_baseline.py`
- V2：`src/train_v2_sequence.py`
- V3：`src/train_v3_ads_torch.py`
- V4：`src/train_v4_transformer_ads_torch.py`
- V5：`src/train_v5_mbcnet_ads_torch.py`
- V6：`src/train_v6_multimodal_simtier_torch.py`

当前重构后，训练脚本已经变为“薄入口”，公共逻辑与模型增量拆分如下：

- 公共训练流程：`src/training/ads_runner.py`
- 公共特征处理：`src/training/feature_blocks.py`
- 公共训练辅助：`src/training/common.py`
- V3 模型基座：`src/models/v3_ads.py`
- V4 增量：`src/models/v4_transformer_ads.py`
- V5 增量：`src/models/v5_mbcnet_ads.py`
- V6 增量：`src/models/v6_multimodal_simtier.py`

推荐阅读顺序也应同步调整为：

1. 先看对应版本训练脚本，理解入口参数与调用关系。
2. 再看 `src/training/ads_runner.py`，理解共享训练流程。
3. 再看对应版本模型文件，只关注相对上一版本新增的结构。

例如：

- 看 V4：`src/train_v4_transformer_ads_torch.py` -> `src/models/v3_ads.py` -> `src/models/v4_transformer_ads.py`
- 看 V5：`src/train_v5_mbcnet_ads_torch.py` -> `src/models/v4_transformer_ads.py` -> `src/models/v5_mbcnet_ads.py`
- 看 V6：`src/train_v6_multimodal_simtier_torch.py` -> `src/models/v5_mbcnet_ads.py` -> `src/models/v6_multimodal_simtier.py`

配置示例（full train + internal eval）：
- `configs/v1_baseline_full_train_eval.yaml`
- `configs/v2_sequence_full_train_eval.yaml`
- `configs/v3_ads_full_train_eval.yaml`
- `configs/v4_transformer_ads_full_train_eval.yaml`
- `configs/v5_mbcnet_ads_full_train_eval.yaml`
- `configs/v6_multimodal_simtier_full_train_eval.yaml`
