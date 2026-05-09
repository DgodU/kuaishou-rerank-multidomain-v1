# 变更日志

> 项目：`kuaishou-rerank-multidomain`
> 范围：基于问答历史、实验文档与代码改动顺序进行汇总。

## 2026-05-05

### [文档] README 主结果口径切回 KuaiRand-1K 固定 10%
- 将 `README.md` 的项目介绍和主实验表调整为 KuaiRand-1K / Fixed 10% 口径。
- 明确 README 主结论：V2 Sequence 在固定 10% 口径下 Valid GAUC 最优；V6 相比 V5 有 GAUC 增益但未超过 V2。
- 更新 `docs/DATA.md`、`docs/REPRODUCIBILITY.md`、`docs/MODELS.md`、`docs/README.md` 和 `experiments/README.md`，区分 KuaiRand-1K 主结果与 KuaiRand-Pure 后续补充实验。
- 在 `experiments/comparison.md` 顶部补充说明，标记其为 README 主结果来源。

### [文档] GitHub 发布前文档体系完善
- 重写根目录 `README.md`，补充项目定位、模型版本、主实验结果、数据说明、环境准备、快速开始和代码阅读入口。
- 更新 `experiments/README.md`，明确实验文档阅读顺序、双测试口径文档、25% 消融文档和维护规范。
- 新增 `docs/` 文档目录：
  - `docs/README.md`
  - `docs/MODELS.md`
  - `docs/DATA.md`
  - `docs/REPRODUCIBILITY.md`
  - `docs/GITHUB_CHECKLIST.md`
- 新增 `CONTRIBUTING.md`，说明贡献方向、实验记录规范和提交前检查项。
- 新增 `.gitignore`，默认忽略数据、日志、输出、checkpoint、本地缓存和会话文件，降低误传大文件与本地敏感路径风险。

## 2026-03-30

### [数据/实验] 严格 25% 全量语料实验套件完成
- 完成 V1~V6 的严格 25% 重跑与消融实验。
- 按 **Valid GAUC** 确认各版本最优变体：
  - V1: `v1_baseline_25pct` (0.6551)
  - V2: `v2_sequence_25pct`（0.7051，全局最优）
  - V3: `v3_ads_25pct_ab1_single_query` (0.6952)
  - V4: `v4_transformer_ads_25pct_ab1_shallow` (0.6963)
  - V5: `v5_mbcnet_ads_25pct_ab2_single_group` (0.6977)
  - V6: `v6_multimodal_simtier_25pct_ab3_low_mm_dim` (0.6980)
- 关键结论：在 25% 数据规模下，V2 仍为最优；V3~V6 虽增强了模型结构复杂度，但未超过 V2。

### [文档] 实验汇总文档创建/更新
- 新增或更新：
  - `experiments/v1_v6_25pct_evolution.md`
  - `experiments/ablation_25pct_all_versions.md`
  - `experiments/comparison_full_train_eval.md`
  - `experiments/comparison.md`
- 补充跨报告导航与统一汇总入口。

### [文档] 消融报告格式升级
- 将 `experiments/ablation_25pct_all_versions.md` 从纯表格总结改为叙述式结构。
- 统一每条消融记录格式：**改动 / 目的 / 结果 / 结论**。

### [配置] 清理非最优 25% 配置
- 删除 15 个非最优 `*25pct*.yaml` 配置文件。
- 每个版本（V1~V6）仅保留 1 个最优 25% 配置。

## 2026-03-31 ~ 2026-04-16

### [文档/知识沉淀] 版本理解与简历/面试材料
- 新增完整版本设计总结：
  - `experiments/version_design_summary.md`
- 新增可扩展的简历/面试总结文件：
  - `resume_project_all_versions.md`
- 删除已废弃旧文件：
  - `resume_v1_v2_project_qa.md`

### [分析] V2 代码流程与变量流转澄清
- 明确 V2 端到端流程（数据加载、表格特征+序列特征、Hash+SVD、MLP、指标评估）。
- 明确 `src/training/metrics.py` 中 AUC/GAUC/LogLoss 的计算路径。

## 2026-04-17

### [代码修复] V1~V6 的 Eval 划分由随机改为按时间（时间顺序）

> 原因：推荐系统任务中验证集应遵循时间顺序，随机划分会引入时间泄漏风险。

#### 1) V1 基线
- 文件：`src/train_baseline.py`
- 改动：
  - 将随机 `train_test_split` 的 eval 划分替换为基于 `time_ms` 的时间顺序划分。
  - 因 `prepare_frame` 会丢弃 `time_ms`，排序时使用 `train_df.loc[train_frame.index, "time_ms"]`。
  - 删除未使用的 `train_test_split` 导入。

#### 2) V2 序列模型
- 文件：`src/train_v2_sequence.py`
- 改动：
  - 将随机 `train_test_split` 的 eval 划分替换为基于 `train_core[time_col]` 的时间顺序划分。
  - 删除未使用的 `train_test_split` 导入。

#### 3) V3 ADS Torch
- 文件：`src/train_v3_ads_torch.py`
- 改动：
  - 将随机 `train_test_split` 的 eval 划分替换为基于 `train_core[time_col]` 的时间顺序划分。
  - 删除未使用的 `train_test_split` 导入。

#### 4) V4 Transformer ADS Torch
- 文件：`src/train_v4_transformer_ads_torch.py`
- 改动：
  - 将随机 `train_test_split` 的 eval 划分替换为基于 `train_core[time_col]` 的时间顺序划分。
  - 删除未使用的 `train_test_split` 导入。

#### 5) V5 MBCNet ADS Torch
- 文件：`src/train_v5_mbcnet_ads_torch.py`
- 改动：
  - 将随机 `train_test_split` 的 eval 划分替换为基于 `train_core[time_col]` 的时间顺序划分。
  - 删除未使用的 `train_test_split` 导入。

#### 6) V6 多模态 SimTier Torch
- 文件：`src/train_v6_multimodal_simtier_torch.py`
- 改动：
  - 将随机 `train_test_split` 的 eval 划分替换为基于 `train_core[time_col]` 的时间顺序划分。
  - 删除未使用的 `train_test_split` 导入。

### [执行策略] 暂缓重训练
- 用户确认因 GPU 资源受限，当前不立即重训。
- 因此本轮仅包含代码层面的划分修正与文档更新。

## 2026-04-24 ~ 2026-04-27

### [代码/训练流程] 统一 train-only 训练协议并补充缓存层
- 统一 V2、baseline、ADS 家族训练流程，全部采用 **train-only internal split**。
- 新增/增强缓存能力，减少重复特征工程与向量化耗时：
  - `src/data/kuairand_loader.py`
  - `src/train_baseline.py`
  - `src/train_v2_sequence.py`
  - `src/training/ads_runner.py`
  - `src/utils/cache.py`
- 可缓存内容覆盖：
  - merged model frame
  - train/eval prepared frame
  - base/sequence/embedding arrays
  - 文本序列与元数据 JSON

### [模型演进] V3 吸收 V3.1 论文对齐实现，清理独立 V3.1 分支
- 将 V3.1 的 PSRG/PCRG 论文对齐核心并入 `src/models/v3_ads.py`。
- 保持 V3 对 V4/V5/V6 的继承接口兼容。
- 清理实验文档中对独立 V3.1 分支的导航与表述冗余：
  - `experiments/comparison.md`
  - `experiments/README.md`

### [工程能力] 新增 checkpoint chain 与安全清理机制
- 新增：`src/utils/checkpoint_chain.py`
- 在 `src/training/ads_runner.py` 中接入：
  - 自动解析上一版本 checkpoint 作为 `init_checkpoint`
  - 数据集签名变化时清理整条链历史 checkpoint
  - 重跑旧版本时清理后续版本 checkpoint，避免 future chain 污染
- 在配置中接入版本链：
  - `V3 -> V4 -> V5 -> V6`

### [执行] 启动 25% 全版本顺序重跑
- 启动顺序：`V1 -> V2 -> V3 -> V4 -> V5 -> V6`
- 当前已确认：
  - V1 完成并生成新 metrics
  - V2 完成并生成新 metrics
- 相关日志：
  - `logs/rerun_all_versions_25pct_20260426_235411.log`

### [文档] 新增项目问题与解决方案记录
- 新增：`question.md`
- 用于记录项目从创建到当前阶段已明确暴露的问题，以及一一对应的解决方案。

## 当前状态
- V1~V6 的代码已统一到 train-only internal split 训练/评估口径。
- 缓存层、checkpoint chain 与 ADS 共享训练流程已完成工程化增强。
- 25% 全版本重跑正在继续推进，当前至少已完成 V1、V2，并继续验证后续链路。
- `question.md` 已建立，可继续沉淀项目问题与解决方案。
