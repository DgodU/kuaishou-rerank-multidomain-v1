# V5 消融报告（固定 25%）

## 基础模型
- Config: `configs/v5_mbcnet_ads_25pct_torch.yaml`
- Valid: AUC `0.775389`, GAUC `0.666117`, LogLoss `0.550768`

## 消融实验

1. **AB1: remove cross branch** (`mbc_cross_layers 2->0`)
   - Config: `configs/v5_mbcnet_ads_25pct_ab1_no_cross.yaml`
   - Valid: AUC `0.768894`, GAUC `0.663854`, LogLoss `0.554616`
   - Effect: 全指标回退，低秩 cross 分支有效。

2. **AB2: single group** (`mbc_group_num 8->1`)
   - Config: `configs/v5_mbcnet_ads_25pct_ab2_single_group.yaml`
   - Valid: AUC `0.768212`, GAUC `0.653113`, LogLoss `0.555611`
   - Effect: 回退最大，分组建模是关键贡献。

3. **AB3: cosine scheduler**
   - Config: `configs/v5_mbcnet_ads_25pct_ab3_cosine.yaml`
   - Valid: AUC `0.774854`, GAUC `0.659013`, LogLoss `0.546456`
   - Effect: LogLoss改善但 GAUC 降低，排序目标下不如 base。

## 结论
- **Kept best**: base `v5_mbcnet_ads_25pct_torch`
- 对下一版本启示：保留 group+cross 双分支结构，再尝试通过多模态分支提供增益。
