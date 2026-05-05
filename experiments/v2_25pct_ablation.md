# V2 消融报告（固定 25%）

## 基础模型
- Config: `configs/v2_sequence_25pct.yaml`
- Valid: AUC `0.776139`, GAUC `0.671705`, LogLoss `0.553864`

## 消融实验

1. **AB1: 缩小序列嵌入** (`hash_dim 4096->512`, `svd_dim 64->8`)
   - Config: `configs/v2_sequence_25pct_ab1_no_seqemb.yaml`
   - Valid: AUC `0.774508`, GAUC `0.668711`, LogLoss `0.551323`
   - Effect: GAUC下降，说明 hash/svd 序列文本表达对排序有贡献。

2. **AB2: 短历史** (`max_seq_len 30->5`)
   - Config: `configs/v2_sequence_25pct_ab2_short_hist.yaml`
   - Valid: AUC `0.756803`, GAUC `0.668959`, LogLoss `0.567693`
   - Effect: AUC/LogLoss明显变差，长历史建模是关键增益点。

3. **AB3: 更大的 MLP + 更强的正则化**
   - Config: `configs/v2_sequence_25pct_ab3_large_mlp.yaml`
   - Valid: AUC `0.775112`, GAUC `0.667803`, LogLoss `0.551332`
   - Effect: 复杂度提升未带来 GAUC 收益，偏过拟合/偏离当前数据规模。

## 结论
- **保留最佳**: 基础模型 `v2_sequence_25pct` (最高 Valid GAUC)
- 对下一版本启示：继续保留长序列窗口与较高维序列表示，不建议在该数据规模下盲目增大 MLP 容量。
