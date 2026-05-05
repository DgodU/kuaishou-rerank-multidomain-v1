# V4 消融报告（固定 25%）

## 基础模型
- Config: `configs/v4_transformer_ads_25pct_torch.yaml`
- Valid: AUC `0.767490`, GAUC `0.663147`, LogLoss `0.553375`

## 消融实验

1. **AB1: 浅层 transformer** (`layers 2->1`, `ff_dim 128->64`)
   - Config: `configs/v4_transformer_ads_25pct_ab1_shallow.yaml`
   - Valid: AUC `0.765911`, GAUC `0.659649`, LogLoss `0.555876`
   - Effect: 明显回退，说明当前深度/前馈容量是有效的。

2. **AB2: 更高的 dropout** (`dropout 0.1->0.2`)
   - Config: `configs/v4_transformer_ads_25pct_ab2_higher_dropout.yaml`
   - Valid: AUC `0.766666`, GAUC `0.662562`, LogLoss `0.554570`
   - Effect: 正则增强后略降，当前数据规模不需要更强 dropout。

3. **AB3: 余弦调度器**
   - Config: `configs/v4_transformer_ads_25pct_ab3_cosine.yaml`
   - Valid: AUC `0.766449`, GAUC `0.662975`, LogLoss `0.554824`
   - Effect: 与 base 接近但仍低于 base。

## 结论
- **保留最佳**: 基础模型 `v4_transformer_ads_25pct_torch`
- 对下一版本启示：保留双层 transformer 兴趣融合，提升点应来自特征交叉而非继续减深。
