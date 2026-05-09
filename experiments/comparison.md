# 实验总对比

本文件是 README 主结果的主要来源。当前首页采用 **KuaiRand-1K / Fixed 10%** 口径展示 V1~V6 的版本演进：V2 序列模型是该口径下 Valid GAUC 最优版本，V6 相比 V5 在 GAUC 上有提升但仍未超过 V2。

## 正式全量重跑与历史消融导航

- README 主结果与 V1~V6 固定 10% 对比：本文 `版本汇总` 中的 V1~V6 Fixed 10% 行
- KuaiRand-Pure 全版本正式全量训练对比与结论：`experiments/comparison_full_train_eval.md`
- 版本演进总览（V1~V6 改动步骤 + 指标变化）：`experiments/v1_v6_25pct_evolution.md`
- 全版本消融总览（V2~V6）：`experiments/ablation_25pct_all_versions.md`
- 分版本消融报告：
  - `experiments/v2_25pct_ablation.md`
  - `experiments/v3_25pct_ablation.md`
  - `experiments/v4_25pct_ablation.md`
  - `experiments/v5_25pct_ablation.md`
  - `experiments/v6_25pct_ablation.md`

 ## 版本汇总

| 版本 | 核心思想 | 目标 | Eval AUC | Eval GAUC | Valid AUC | Valid GAUC | Valid LogLoss | 与前一版本对比 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| baseline_ads_no_psrgpcrg (Full Train Eval) | 作为 V3 的前置 ADS 基线，保留 V3 的 tabular+sequence+ADS attention 主干，但删除 `PSRG/PCRG` | is_click | 0.8062 | 0.6899 | 0.7636 | 0.6072 | 0.5711 | 作为正式 scheme A 口径对照，当前结果显示去掉 `PSRG/PCRG` 后反而优于本轮 V3/V4-V6，需继续排查复杂模块训练收益 |
| V3 ADS Paper-Aligned (Fixed 25%, Train-only Eval) | 严格对齐 ADS 论文 PSRG/PCRG：`Wshared ⊙ Wprivate` 序列个性化 + shared/private query；仅用 train 内部时间 eval，不使用外部 valid/test | is_click | 0.7881 | 0.6784 | N/A | N/A | N/A | 当前 V3 已吸收原独立论文对齐分支的结构与评估口径，但本轮 25% 重跑仍未超过更强的轻量序列基线 |
| V6 Multimodal SimTier-Style (Fixed 10%, PyTorch) | 在 V5 基础上引入 item 多模态语义向量与 SimTier 风格 target-history semantic attention | is_click | 0.7878 | 0.6871 | 0.7820 | 0.6864 | 0.5518 | 相比 V5，GAUC 提升（+0.20%） |
| V5 MBCNet-Style ADS (Fixed 10%, PyTorch) | 在 V4 基础上引入分组交叉分支 + 低秩交叉分支 + 深度分支融合 | is_click | 0.7873 | 0.6850 | 0.7822 | 0.6844 | 0.5527 | Eval 提升，但 valid 泛化稳定性不足 |
| V4 Transformer ADS (Fixed 10%, PyTorch) | 在 V3 ADS 上加入 Self-Attention + Target-Attention + Interest FFN 融合 | is_click | 0.7851 | 0.6823 | 0.7821 | 0.6845 | 0.5420 | 相比 V3 小幅提升 |
| V3 ADS-Style Sequence (Fixed 10%, PyTorch) | 固定 10% 数据集 + ADS 思想的 PyTorch 端到端参数化实现（PSRG/PCRG 可学习） | is_click | 0.7855 | 0.6835 | 0.7817 | 0.6843 | 0.5417 | 相比 V2 略有回退，但完成 GPU-PyTorch 训练链路 |
| V2 Sequence (Fixed 10%, Optimized) | 固定 10% 数据集 + 序列建模（`user_id+time_ms`）+ `tab` domain/context + 优化特征工程 | is_click | 0.7887 | 0.6892 | 0.7841 | 0.6881 | 0.5387 | 相比同数据集 V1 显著提升 |
| V1 Baseline (Fixed 10%) | 固定 10% 数据集 + LR baseline | is_click | 0.7199 | 0.6533 | 0.7173 | 0.6552 | 0.6295 | 作为与 V2 公平对照基线 |
| V1 Baseline (Full Data Rerun) | Static tabular baseline with user/item/domain features + Logistic Regression (all rows) | is_click | 0.7202 | 0.6530 | 0.7167 | 0.6547 | 0.6303 | AUC 下降，GAUC 在 valid 上更稳，训练样本显著增加 |
| V1 Baseline | Static tabular baseline with user/item/domain features + Logistic Regression | is_click | 0.7447 | 0.6482 | 0.7388 | 0.6719 | 0.6613 | Initial version |

 ## 版本对比说明

 ### V1 Baseline

- **优点**
  - 完成了项目的数据读取、特征拼接、训练和评估闭环
  - 提供了可复现实验起点
  - 已纳入基础场景域特征 `tab`

- **不足**
  - 没有序列建模
  - 没有跨域动态参数或动态表示学习
  - 没有高阶交叉与多模态

### V1 Baseline (Full Data Rerun)

- **相对上一版 V1 的改动**
  - `max_train_rows/max_valid_rows` 从采样改为全量
  - 增加了数据加载、训练、评估与结果落盘日志
  - 后台 `nohup` 脚本支持断连持续训练

- **相对上一版 V1 的指标变化**
  - Eval AUC: `0.7447 -> 0.7202` (-0.0245)
  - Eval GAUC: `0.6482 -> 0.6530` (+0.0048)
  - Valid AUC: `0.7388 -> 0.7167` (-0.0221)
  - Valid GAUC: `0.6719 -> 0.6547` (-0.0172)
  - Valid LogLoss: `0.6613 -> 0.6303` (improved, lower is better)

### V1 Baseline (Fixed 10%)

- **数据集口径**
  - 先固定采样 10% 并落盘：`data/processed/kuairand_10pct_fixed`
  - 训练与测试均直接读取固定文件，不再运行时重采样

- **指标**
  - Eval AUC/GAUC/LogLoss: `0.7199 / 0.6533 / 0.6156`
  - Valid AUC/GAUC/LogLoss: `0.7173 / 0.6552 / 0.6295`

### baseline_ads_no_psrgpcrg

- **相对 V3 ADS 的改动**
  - 删除 `PSRG`：不再对历史序列做个性化重映射。
  - 删除 `PCRG`：不再生成 shared/private multi-query，仅保留单 query 的目标 attention。
  - 保留 `V3` 的输入接口、`extract_v3_features` / `score_logits` 风格、MLP head 与共享训练框架。

- **当前状态**
  - 已新增模型文件：`src/models/baseline_ads_no_psrgpcrg.py`
  - 已新增训练入口：`src/train_baseline_ads_no_psrgpcrg_torch.py`
  - 已新增配置文件：`configs/baseline_ads_no_psrgpcrg_full_train_eval.yaml`
  - 已新增实验记录：`experiments/baseline_ads_no_psrgpcrg.md`
  - 已完成正式运行，指标已同步到对比文档。

### V2 Sequence (Fixed 10%, Optimized)

- **相对 V1 Baseline (Fixed 10%) 的改动**
  - 同一固定数据集，确保对比口径一致
  - 加入时序行为序列与 `tab` domain/context
  - 类别 target encoding + 数值标准化 + recency `log1p` 缩放
  - 更高容量的 sequence embedding 与更稳训练超参

- **相对 V1 Baseline (Fixed 10%) 的指标变化**
  - Eval AUC: `0.7199 -> 0.7887` (+0.0688)
  - Eval GAUC: `0.6533 -> 0.6892` (+0.0359)
  - Valid AUC: `0.7173 -> 0.7841` (+0.0668)
  - Valid GAUC: `0.6552 -> 0.6881` (+0.0329)
  - Valid LogLoss: `0.6295 -> 0.5387` (improved, lower is better)

### V3 ADS-Style Sequence (Fixed 10%, PyTorch)

- **相对 V2 Sequence (Fixed 10%, Optimized) 的改动**
  - 使用 PyTorch 重写 ADS 风格模块，PSRG/PCRG 参数可学习并在 GPU 上训练。
  - 保留 V2 的 tabular + 序列统计 + Hash/SVD embedding 作为输入底座。
  - 训练策略采用 mini-batch + AdamW + early stopping。

- **相对 V2 Sequence (Fixed 10%, Optimized) 的指标变化**
  - Eval AUC: `0.7887 -> 0.7855` (-0.0032)
  - Eval GAUC: `0.6892 -> 0.6835` (-0.0057)
  - Valid AUC: `0.7841 -> 0.7817` (-0.0024)
  - Valid GAUC: `0.6881 -> 0.6843` (-0.0038)
  - Valid LogLoss: `0.5387 -> 0.5417` (worse, higher is worse)

### V4 Transformer ADS (Fixed 10%, PyTorch)

- **相对 V3 ADS-Style Sequence (Fixed 10%, PyTorch) 的改动**
  - 在 ADS 表征后增加 Transformer Self-Attention 强化序列兴趣上下文。
  - 增加 Target-Attention 与 Interest FFN，提升候选相关兴趣抽取能力。

- **相对 V3 ADS-Style Sequence (Fixed 10%, PyTorch) 的指标变化**
  - Eval AUC: `0.7855 -> 0.7851` (-0.0004)
  - Eval GAUC: `0.6835 -> 0.6823` (-0.0011)
  - Valid AUC: `0.7817 -> 0.7821` (+0.0004)
  - Valid GAUC: `0.6843 -> 0.6845` (+0.0002)
  - Valid LogLoss: `0.5417 -> 0.5420` (worse, slightly higher)

### V5 MBCNet-Style ADS (Fixed 10%, PyTorch)

- **相对 V4 Transformer ADS (Fixed 10%, PyTorch) 的改动**
  - 引入分组交叉分支，增强字段级记忆能力。
  - 引入低秩交叉分支，提升显式交叉建模能力。
  - 与深度分支做融合，形成 MBCNet 风格多分支结构。

- **相对 V4 Transformer ADS (Fixed 10%, PyTorch) 的指标变化**
  - Eval AUC: `0.7851 -> 0.7873` (+0.0022)
  - Eval GAUC: `0.6823 -> 0.6850` (+0.0027)
  - Valid AUC: `0.7821 -> 0.7822` (+0.0002)
  - Valid GAUC: `0.6845 -> 0.6844` (-0.0000)
  - Valid LogLoss: `0.5420 -> 0.5527` (worse, significantly higher)

- **成功点 / 不足**
  - 成功：提升了 Eval 指标，说明结构容量有增益。
  - 失败：Valid LogLoss 恶化明显，泛化稳定性不佳。

### V6 Multimodal SimTier-Style (Fixed 10%, PyTorch)

- **相对 V5 MBCNet-Style ADS (Fixed 10%, PyTorch) 的改动**
  - 使用 `tag/music_id/music_type/video_type/upload_type` 构建 item 多模态语义向量。
  - 引入 SimTier 风格 target-history semantic attention 建模语义兴趣。
  - 通过多模态分支权重缩放与冻结 embedding 提升训练稳定性。

- **相对 V5 MBCNet-Style ADS (Fixed 10%, PyTorch) 的指标变化**
  - Eval AUC: `0.7873 -> 0.7878` (+0.0005)
  - Eval GAUC: `0.6850 -> 0.6871` (+0.0021)
  - Valid AUC: `0.7822 -> 0.7820` (-0.0002)
  - Valid GAUC: `0.6844 -> 0.6864` (+0.0020)
  - Valid LogLoss: `0.5527 -> 0.5518` (improved, lower is better)

- **成功点 / 不足**
  - 成功：V6 相比 V5 在 GAUC 上实现稳定提升。
  - 不足：仍未超过 V2 的 GAUC 0.6881，后续需继续优化跨模态与序列主干耦合方式。

 ## 后续版本更新规则

后续每次新增版本时，建议：

1. 新建一个 `vX_xxx.md` 文件记录完整实验
2. 在本文件顶部表格追加一行
3. 明确写出相对上一版本的：
   - 特征变化
   - 模型变化
   - 数据变化
   - 指标增减
   - 成功点与失败点
