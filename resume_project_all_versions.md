# 推荐算法实习简历项目汇总（可持续追加版）

## 0. 使用说明
本文件用于统一维护该项目各版本（V1、V2、V3...）的简历素材与面试问答。
后续新增版本时，直接按「第 2 节版本模板」追加即可。

---

## 1. 项目总览（统一口径）
- 项目方向：短视频多域推荐重排（CTR 预估）
- 数据：KuaiRand-1K 固定 10%（离线 eval/valid）
- 目标：通过版本迭代持续提升 AUC/GAUC，降低 LogLoss
- 通用评估指标：AUC、GAUC、LogLoss

### 1.1 全版本指标看板（持续更新）
| 版本 | 核心架构 | Valid AUC | Valid GAUC | Valid LogLoss | 相对上一版结论 |
|---|---|---:|---:|---:|---|
| V1 | LR + 表格特征 | 0.7173 | 0.6552 | 0.6295 | 基线建立 |
| V2 | 序列特征 + Hash/SVD + MLP | 0.7841 | 0.6881 | 0.5387 | 明显提升 |
| V3 | ADS-style PSRG/PCRG | 0.7817 | 0.6843 | 0.5417 | 完成神经兴趣建模链路，但低于 V2 |
| V4 | Transformer ADS | 0.7821 | 0.6845 | 0.5420 | 引入序列上下文编码，小幅改善 Valid GAUC |
| V5 | MBCNet-style ADS | 0.7822 | 0.6844 | 0.5527 | Eval 提升，Valid 泛化稳定性不足 |
| V6 | Multimodal SimTier-style | 0.7820 | 0.6864 | 0.5518 | 相比 V5 提升 GAUC，但仍未超过 V2 |

---

## 2. 版本模板（新增版本时复制本节）

> 建议复制以下模板，命名为「## VX - xxx」。

### 2.X 版本定位
- 本版要解决的问题：
- 相比上一版的关键变化：

### 2.X 关键步骤（流程）
1. 数据与切分：
2. 特征工程：
3. 向量化/编码：
4. 模型训练：
5. 评估与落盘：

### 2.X 技术与架构
- 技术栈：
- 模型结构：
- 工程侧实现要点：

### 2.X 实验结果
- Eval：AUC / GAUC / LogLoss
- Valid：AUC / GAUC / LogLoss
- 特征维度/参数量/耗时（可选）：

### 2.X 相对上一版有效改进
- AUC：
- GAUC：
- LogLoss：
- 结论：

### 2.X 简历可写（3条）
- 
- 
- 

### 2.X 面试问答（本版）
- Q1：
  - A：
- Q2：
  - A：

---

## 3. V1 - 逻辑回归基线

### 3.1 版本定位
- 目标：建立稳定可复现的离线基线，打通数据、训练、评估闭环。
- 相比“无基线状态”：提供后续版本可对比的统一评估口径。

### 3.2 关键步骤（流程）
1. 数据构建：合并日志、用户特征、物料特征，生成 train/valid。
2. 特征处理：
   - Dense：中位数填充 + 标准化
   - Categorical：众数填充 + One-Hot
3. 切分：train 内部按标签分层切分 train/eval。
4. 训练：`LogisticRegression`。
5. 评估：AUC、GAUC、LogLoss。

### 3.3 技术与架构
- 技术栈：`scikit-learn`（`ColumnTransformer` + `Pipeline` + `LogisticRegression`）
- 架构形态：表格特征线性模型（LR Baseline）

### 3.4 实验结果（10%）
- Eval：AUC **0.7199** / GAUC **0.6533** / LogLoss **0.6156**
- Valid：AUC **0.7173** / GAUC **0.6552** / LogLoss **0.6295**
- 特征规模：34（21 dense + 13 categorical）

### 3.5 相对上一版有效改进
- 不适用（起始基线版本）。

### 3.6 简历可写（3条）
- 搭建推荐重排 CTR 离线基线，完成数据处理、分层切分、训练评估与指标落盘全链路。
- 基于 21 个连续特征与 13 个离散特征构建 LR 模型，形成可复现实验对照组。
- 在 KuaiRand-1K 固定 10% 数据上取得 Valid AUC 0.7173，为后续序列模型迭代提供统一评估基准。

### 3.7 面试问答（本版）
- Q1：为什么需要先做 LR 基线？
  - A：先确保数据与评估链路稳定，再进行模型升级，能清晰归因效果变化。
- Q2：V1 的最大价值是什么？
  - A：低成本建立可复现对照，明确后续版本是否真实有效。

---

## 4. V2 - 序列 Hash + SVD + MLP

### 4.1 版本定位
- 目标：引入用户行为序列信息，提升 CTR 预测效果。
- 相比 V1：从“纯表格线性模型”升级为“表格+序列融合的非线性模型”。

### 4.2 关键步骤（流程）
1. 表格特征升级：
   - Dense：中位数填充 + `StandardScaler`
   - Categorical：平滑 Target Encoding（替代 One-Hot）
2. 序列特征构建：按 `(user_id, time_ms)` 生成历史，提取 7 维统计特征。
3. 序列文本向量化：行为 token -> `HashingVectorizer(4096)` -> `TruncatedSVD(64)`。
4. 特征融合：`base_tabular + seq_stats + seq_embedding`。
5. 模型训练：`MLPClassifier`（hidden=[256,128,64], early stopping）。

### 4.3 技术与架构
- 技术栈：`pandas` + `numpy` + `scikit-learn`
- 特征技术：Target Encoding、序列统计、Hash Trick、SVD
- 架构形态：多源特征拼接 + MLP 二分类

### 4.4 实验结果（10%）
- Eval：AUC **0.7887** / GAUC **0.6892** / LogLoss **0.5335**
- Valid：AUC **0.7841** / GAUC **0.6881** / LogLoss **0.5387**
- 输入维度：105（序列统计 7 维，序列 embedding 64 维）

### 4.5 相对 V1 有效改进
- Valid AUC：**+0.0669**（0.7173 -> 0.7841）
- Valid GAUC：**+0.0329**（0.6552 -> 0.6881）
- Valid LogLoss：**-0.0908**（0.6295 -> 0.5387）
- 结论：序列行为信息显著增强了短期兴趣建模能力。

### 4.6 简历可写（3条）
- 设计并实现序列增强 CTR 模型（Target Encoding + 序列统计 + Hash/SVD + MLP 融合）。
- 构建用户时序行为特征管线，将可变长行为序列映射为稠密向量并与表格特征联合建模。
- 在同数据集下将 Valid AUC 从 0.7173 提升至 0.7841，LogLoss 从 0.6295 降至 0.5387。

### 4.7 面试问答（本版）
- Q1：V2 最关键的提升来自哪里？
  - A：引入序列信息（7维统计 + Hash/SVD 序列 embedding）并与表格特征融合，提高用户兴趣表达能力。
- Q2：为什么类别特征改用 Target Encoding？
  - A：高基数类别下 One-Hot 稀疏且维度膨胀，Target Encoding 更紧凑且便于与连续/序列特征融合。
- Q3：如何避免序列特征泄漏？
  - A：按用户时间排序构建历史，样本仅使用过去行为；valid 特征构造承接 train 历史状态。

---

## 5. 通用面试问答（跨版本）
- Q：为什么同时看 AUC、GAUC、LogLoss？
  - A：AUC看整体排序区分能力，GAUC更贴近用户分组效果，LogLoss反映概率质量与稳定性。
- Q：如果继续优化下一版，会优先做什么？
  - A：做消融实验、时间切分验证、并升级序列编码器（如 attention/transformer）。

---

## 6. 30 秒自我介绍口述版
我在 KuaiRand-1K 固定 10% 数据上做了多域推荐重排 CTR 的版本迭代。先用 V1 建立可复现 LR 基线，跑通数据到评估闭环，Valid AUC 达到 0.7173；再在 V2 引入序列建模，包括行为统计特征和 Hash+SVD 序列表征，并与表格特征融合到 MLP 中，将 Valid AUC 提升到 0.7841、GAUC 提升到 0.6881、LogLoss 降到 0.5387。后续 V3~V6 继续探索 ADS、Transformer、MBCNet 和多模态语义相似度分支，其中 V6 相比 V5 在 GAUC 上有提升，但整体仍说明强序列特征是当前最核心收益来源。
