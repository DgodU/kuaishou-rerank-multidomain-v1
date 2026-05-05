# 全版本消融总结（严格 25%）

## 文档范围

- Dataset: `data/processed/kuairand_25pct_fixed`
- Metric for winner selection: **Valid GAUC**
- Covered versions: V2~V6 (V1 has no ablation branch)

## 如何阅读本报告

每个版本都按同一结构说明：

1. **做这组消融的目的**（想验证什么）
2. **每个 ablation 的具体改动**（改了哪些模块/超参）
3. **结果**（Eval/Valid 指标）
4. **结论**（这个改动是否有效，下一版保留什么）

## V2 消融说明

### 目的

- 想确认 V2 的增益到底来自哪里：是序列表示、历史窗口长度，还是 MLP 容量。

### Base

- 配置：`v2_sequence_25pct`
- 结果：Eval GAUC `0.707189`，Valid GAUC `0.705077`，Valid LogLoss `0.534660`

### AB1：`v2_sequence_25pct_ab1_no_seqemb`

- 改动：降低序列表示能力（弱化 hash/svd 序列 embedding 贡献）。
- 目的：验证“序列 embedding 是否必要”。
- 结果：Valid GAUC `0.704910`（低于 base），Valid LogLoss `0.529539`。
- 结论：序列 embedding 对 GAUC 有正贡献。

### AB2：`v2_sequence_25pct_ab2_short_hist`

- 改动：缩短历史窗口（`max_seq_len` 从长历史改为短历史）。
- 目的：验证“长行为历史是否关键”。
- 结果：Valid GAUC `0.701854`（三组里降幅最大），Valid LogLoss `0.540913`。
- 结论：长历史建模是 V2 排序能力的核心来源。

### AB3：`v2_sequence_25pct_ab3_large_mlp`

- 改动：增大 MLP 容量并配合更强正则。
- 目的：验证“加大 dense head 是否还能提升排序”。
- 结果：Valid GAUC `0.703253`，仍低于 base；Valid LogLoss `0.530095`。
- 结论：在 25% 数据规模上，盲目增大 MLP 容量并不带来 GAUC 收益。

### 小结

- V2 最优仍是 base（`v2_sequence_25pct`）。
- 下一版应优先保留长序列信息，不应把优化重心放在单纯堆大 MLP。

## V3 消融说明

### 目的

- 想验证 ADS 风格模块里哪些组件真正影响排序：query 数量、PSRG 容量、调度策略。

### Base

- 配置：`v3_ads_25pct_torch`
- 结果：Eval GAUC `0.693781`，Valid GAUC `0.693511`，Valid LogLoss `0.542418`

### AB1：`v3_ads_25pct_ab1_single_query`

- 改动：将多 query 兴趣抽取改为 single-query 路径。
- 目的：验证“更简化 query 路径是否更稳”。
- 结果：Valid GAUC `0.695248`（该版本最优），Valid LogLoss `0.534795`。
- 结论：在 25% 数据上，简化 query 反而提升了泛化稳定性。

### AB2：`v3_ads_25pct_ab2_small_psrg`

- 改动：降低 PSRG 容量。
- 目的：验证“更小的兴趣生成器是否够用”。
- 结果：Valid GAUC `0.694107`（高于 base，低于 AB1），Valid LogLoss `0.534795`。
- 结论：PSRG 可适度简化，但不是最优点。

### AB3：`v3_ads_25pct_ab3_cosine_stable`

- 改动：引入 cosine 学习率调度。
- 目的：验证“优化稳定性改动是否能转化为排序收益”。
- 结果：Valid GAUC `0.693763`（接近 base，未超过 AB1），Valid LogLoss `0.540292`。
- 结论：调度改动没有形成显著 GAUC 收益。

### 小结

- V3 最优为 `v3_ads_25pct_ab1_single_query`。
- 说明该规模下复杂兴趣结构不一定占优，结构简化反而更稳。

## V4 消融说明

### 目的

- 想确认 Transformer-ADS 在该数据规模下对“深度/正则/调度”的敏感性。

### Base

- 配置：`v4_transformer_ads_25pct_torch`
- 结果：Eval GAUC `0.696014`，Valid GAUC `0.696176`，Valid LogLoss `0.534612`

### AB1：`v4_transformer_ads_25pct_ab1_shallow`

- 改动：把 transformer 做浅（降层数、降前馈容量）。
- 目的：验证“轻量结构是否更适配 25% 数据”。
- 结果：Valid GAUC `0.696299`（边际优于 base），Valid LogLoss `0.533606`。
- 结论：该规模下浅层结构略占优。

### AB2：`v4_transformer_ads_25pct_ab2_higher_dropout`

- 改动：提升 dropout 强度。
- 目的：验证“更强正则能否提升泛化”。
- 结果：Valid GAUC `0.694884`，Valid LogLoss `0.536096`。
- 结论：正则过强，反而损伤排序性能。

### AB3：`v4_transformer_ads_25pct_ab3_cosine`

- 改动：引入 cosine 调度。
- 目的：验证“优化策略是否带来净提升”。
- 结果：Valid GAUC `0.696132`（接近 base，低于 AB1），Valid LogLoss `0.533938`。
- 结论：有稳定性收益但不足以成为最优。

### 小结

- V4 最优为 `v4_transformer_ads_25pct_ab1_shallow`（幅度很小）。
- 结论是：结构轻量化比加强正则更有效。

## V5 消融说明

### 目的

- 想验证 MBCNet 的两个关键设计（cross 与 group）是否都必须存在。

### Base

- 配置：`v5_mbcnet_ads_25pct_torch`
- 结果：Eval GAUC `0.697511`，Valid GAUC `0.696589`，Valid LogLoss `0.554925`

### AB1：`v5_mbcnet_ads_25pct_ab1_no_cross`

- 改动：去掉 cross 分支。
- 目的：验证“显式交叉分支是否有贡献”。
- 结果：Valid GAUC `0.696255`（低于 base），Valid LogLoss `0.538108`。
- 结论：cross 分支对 GAUC 有贡献。

### AB2：`v5_mbcnet_ads_25pct_ab2_single_group`

- 改动：将多组 group 退化为单组。
- 目的：验证“多组设计在该规模是否必要”。
- 结果：Valid GAUC `0.697734`（版本最优），Valid LogLoss `0.556417`。
- 结论：GAUC 视角下，简化 group 结构更优。

### AB3：`v5_mbcnet_ads_25pct_ab3_cosine`

- 改动：引入 cosine 调度。
- 目的：验证“优化策略改动是否带来稳定收益”。
- 结果：Valid GAUC `0.697107`，Valid LogLoss `0.552288`。
- 结论：效果接近，但未超过 AB2。

### 小结

- V5 最优为 `v5_mbcnet_ads_25pct_ab2_single_group`。
- 说明 25% 数据规模下，过复杂的 group 划分可能冗余。

## V6 消融说明

### 目的

- 想验证多模态 SimTier 分支到底“有无效益 + 哪个点最敏感”：
  - 去掉多模态分支是否会退化
  - multimodal embedding 是否适合端到端训练
  - 语义维度能否压缩

### Base

- 配置：`v6_multimodal_simtier_25pct_torch`
- 结果：Eval GAUC `0.699562`，Valid GAUC `0.696863`，Valid LogLoss `0.542405`

### AB1：`v6_multimodal_simtier_25pct_ab1_no_mm`

- 改动：关闭多模态分支。
- 目的：验证“多模态分支是否真的有增益”。
- 结果：Valid GAUC `0.696568`（低于 base），Valid LogLoss `0.544180`。
- 结论：多模态分支本身对排序是有贡献的。

### AB2：`v6_multimodal_simtier_25pct_ab2_trainable_mm`

- 改动：改为可训练 multimodal embedding。
- 目的：验证“端到端多模态训练是否更优”。
- 结果：Valid GAUC `0.689147`（降幅最大），Valid LogLoss `0.550469`。
- 结论：该设置训练不稳，明显伤害泛化。

### AB3：`v6_multimodal_simtier_25pct_ab3_low_mm_dim`

- 改动：降低多模态语义维度。
- 目的：验证“紧凑多模态表示是否更稳”。
- 结果：Valid GAUC `0.698033`（版本最优），Valid LogLoss `0.548900`。
- 结论：低维语义在 GAUC 上更稳，优于 base。

### 小结

- V6 最优为 `v6_multimodal_simtier_25pct_ab3_low_mm_dim`。
- 多模态有效，但端到端训练策略需更谨慎，当前更适合受限容量方案。

## 最终保留版本

- V1: `v1_baseline_25pct`
- V2: `v2_sequence_25pct`
- V3: `v3_ads_25pct_ab1_single_query`
- V4: `v4_transformer_ads_25pct_ab1_shallow`
- V5: `v5_mbcnet_ads_25pct_ab2_single_group`
- V6: `v6_multimodal_simtier_25pct_ab3_low_mm_dim`
