# V3 消融报告（固定 25%）

## 基础模型
- Config: `configs/v3_ads_25pct_torch.yaml`
- Valid: AUC `0.762783`, GAUC `0.658021`, LogLoss `0.561091`

## 消融实验

1. **AB1: 单个 PCRG 查询** (`pcrg_num_queries 4->1`)
   - Config: `configs/v3_ads_25pct_ab1_single_query.yaml`
   - Valid: AUC `0.761820`, GAUC `0.654976`, LogLoss `0.558567`
   - Effect: GAUC下降，说明多兴趣 query 对排序有正贡献。

2. **AB2: 较小的 PSRG 容量** (`item_emb_dim 32->24`, `psrg_hidden_dim 48->16`)
   - Config: `configs/v3_ads_25pct_ab2_small_psrg.yaml`
   - Valid: AUC `0.764353`, GAUC `0.657383`, LogLoss `0.560159`
   - Effect: AUC略升但 GAUC略降，PSRG容量缩小削弱了人群排序一致性。

3. **AB3: 余弦调度稳定化**
   - Config: `configs/v3_ads_25pct_ab3_cosine_stable.yaml`
   - Valid: AUC `0.763197`, GAUC `0.657981`, LogLoss `0.559388`
   - Effect: 与 base 接近，但 GAUC 未超 base。

## 结论
- **保留最佳模型**: base `v3_ads_25pct_torch`
- 对下一版本启示：保留 PCRG 多 query 与当前 PSRG 容量，优化重点放在更高层兴趣融合。
