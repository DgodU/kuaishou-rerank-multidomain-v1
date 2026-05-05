# Baseline ADS No-PSRG/PCRG

## 版本信息

- **版本名称**: baseline_ads_no_psrgpcrg
- **阶段目标**: 构造一个位于 V3 ADS 之前的 ADS 基线版本
- **模型类型**: ADS-style sequence model baseline
- **主任务**: `is_click`
- **对比上一版本**: 相比 V3 ADS，删除 `PSRG` 与 `PCRG`，保留相同的输入底座、ADS attention 汇聚方式、MLP 头和训练框架

## 方案改动

- **数据改动**: 无，直接复用 V3 的数据读取、特征构造、时间切分与序列构造流程
- **特征改动**: 无，直接复用 `base_feat + seq_stats + Hash/SVD seq emb` 输入底座
- **模型改动**:
  - 删除 `PSRG` 个性化序列重映射
  - 删除 `PCRG` shared/private multi-query 生成
  - 保留单 query ADS attention、交互统计和 MLP head
  - 保留 `extract_v3_features` / `score_logits` 风格接口，便于与 V3 对照
- **损失函数/训练策略改动**: 无，直接复用 `ads_runner`
- **推理或评估改动**: 无

## 实验配置

- **训练数据**: `standard 4_08~4_21 + standard 4_22~4_30`
- **验证数据**: `standard 5_01~5_08`，仅用于调参和 early stopping
- **测试数据**: `random 4_22~5_08`，仅用于最终无偏评估
- **标签**: `is_click`
- **关键超参数**:
  - `item_emb_dim=32`
  - `max_seq_len=30`
  - `hidden_units=[384, 192, 96]`
  - `batch_size=2048`

## 日志记录节点（必填）

- **数据处理进度日志**: 运行后补充
- **训练进度日志**: 运行后补充
- **评估进度日志**: 运行后补充
- **简略结果摘要**:
  - 当前已完成代码接入
  - 该版本作为 V3 的结构性前置基线，可直接复用共享训练器运行
  - 预期主要用于回答“去掉 PSRG/PCRG 后，ADS 主干本身能达到什么水平”

## 实验结果

### 评估指标

- **AUC**: 待运行
- **GAUC**: 待运行
- **LogLoss**: 待运行

### 验证指标

- **AUC**: 待运行
- **GAUC**: 待运行
- **LogLoss**: 待运行

## 相比上一版本的变化

- **提升点**:
  - 结构更简单
  - 参数量更低
  - 更适合作为 V3 的直接前置对照基线
- **下降点**:
  - 去除了个性化历史重映射与多兴趣 query 生成，表达能力预计弱于 V3
- **可能原因**:
  - V3 的增益主要来自 `PSRG/PCRG`；移除后只保留最基础的候选-历史 attention

## 结论

- **本版本是否值得保留**: 是，值得保留为 V3 的前一版结构基线
- **下一步计划**:
  - 运行该版本并记录指标
  - 与 V3 做一对一对照，分析 `PSRG/PCRG` 的净增益
