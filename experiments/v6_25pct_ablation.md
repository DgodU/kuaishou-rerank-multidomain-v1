# V6 消融报告（固定 25%）

## 基础模型
- Config: `configs/v6_multimodal_simtier_25pct_torch.yaml`
- Valid: AUC `0.774403`, GAUC `0.663974`, LogLoss `0.550762`

## 消融实验

1. **AB1: 禁用多模态分支** (`multimodal_scale 0.12->0.0`)
   - Config: `configs/v6_multimodal_simtier_25pct_ab1_no_mm.yaml`
   - Valid: AUC `0.773297`, GAUC `0.662145`, LogLoss `0.550988`
   - Effect: GAUC下降，说明多模态分支对排序有正向贡献。

2. **AB2: 可训练多模态嵌入** (`multimodal_trainable false->true`)
   - Config: `configs/v6_multimodal_simtier_25pct_ab2_trainable_mm.yaml`
   - Valid: AUC `0.775776`, GAUC `0.662709`, LogLoss `0.547640`
   - Effect: AUC/LogLoss改善，但 GAUC低于 base，排序泛化不稳。

3. **AB3: 降低多模态语义维度** (`mm svd_dim 24->8`)
   - Config: `configs/v6_multimodal_simtier_25pct_ab3_low_mm_dim.yaml`
   - Valid: AUC `0.775095`, GAUC `0.661827`, LogLoss `0.549013`
   - Effect: 压缩语义维度损失了 GAUC。

## 结论
- **保留最佳**: 基础模型 `v6_multimodal_simtier_25pct_torch`
- 总结：V6 在 25% 数据上未超过 V5，当前多模态增益有限，后续建议做 domain-aware multimodal gate 而非直接增强表示容量。
