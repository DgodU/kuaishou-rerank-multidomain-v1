# 实验文档目录说明

这个目录用于统一维护项目各版本的实验记录、版本对比、25% 固定数据集重跑结果、全量训练双测试结果，以及版本演进总结。

文档主要覆盖以下内容：

- **版本目标与方案思路**
- **数据、特征与训练配置**
- **Valid / Standard Test / Random Test 指标结果**
- **相比上一版本的改动与结论**
- **消融实验与保留版本说明**
- **推荐阅读路径与版本演进关系**

## 推荐阅读顺序

如果你想快速理解整个项目，建议按下面顺序阅读：

1. `comparison.md`
   - 查看所有版本的总览、关键差异与导航入口。
2. `comparison_full_train_eval_dualtest_20260428.md`
   - 查看当前最重要的全量训练双测试口径结果。
3. `version_design_summary.md`
   - 查看 V1~V6 的设计思路、输入结构与版本演进逻辑。
4. `ablation_25pct_all_versions.md`
   - 查看 V2~V6 的 25% 数据集消融结论与保留策略。
5. 各单版本实验文档
   - 按需深入查看某个版本的具体实验记录。

## 当前主要文档

- `comparison.md`
  - 全版本总入口，包含版本摘要、对比说明和导航链接。
- `comparison_full_train_eval_dualtest_20260428.md`
  - 全量训练 + standard/random 双测试口径的统一对比结果。
- `comparison_full_train_eval.md`
  - 正式全量训练 + 内部时间切分 eval 的统一对比结果。
- `comparison_pure_full_train_eval_20260427.md`
  - Pure 数据全量训练阶段性对比记录。
- `version_design_summary.md`
  - V1~V6 的结构设计总览与阅读路径说明。
- `ablation_25pct_all_versions.md`
  - V2~V6 的统一消融总结。
- `template.md`
  - 新版本实验记录模板。

## 双测试口径文档

- `comparison_full_train_eval_dualtest_20260428.md`
  - 当前 GitHub 首页推荐引用的主要结果表。
- `din_dualtest_baseline/`
  - DIN 双测试基线实验记录。
- `pure_random_ads_no_psrg_pcrg/`
  - random 数据口径相关补充实验记录。

## 单版本实验记录

- `v1_baseline.md`
- `v1_baseline_10pct.md`
- `v2_sequence_10pct.md`
- `v3_ads_10pct_torch.md`
- `v4_transformer_ads_10pct_torch.md`
- `v5_mbcnet_ads_10pct_torch.md`
- `v6_multimodal_simtier_10pct_torch.md`

## 25% 数据集相关文档

- `v1_v6_25pct_evolution.md`
  - V1~V6 在固定 25% 数据集上的版本演进概览。
- `v2_25pct_ablation.md`
- `v3_25pct_ablation.md`
- `v4_25pct_ablation.md`
- `v5_25pct_ablation.md`
- `v6_25pct_ablation.md`

## 维护建议

后续继续迭代时，建议保持以下规范：

- **单版本实验文档**：重点写“相对上一版本改了什么”。
- **对比文档**：重点写“哪些版本值得保留，为什么”。
- **消融文档**：重点写“改动 / 目的 / 结果 / 结论”。
- **结果口径**：明确数据范围、切分方式、指标来源和配置文件。
- **发布前检查**：避免把 `outputs/`、`logs/`、`checkpoints/` 中的大文件或本地路径日志提交到仓库。
