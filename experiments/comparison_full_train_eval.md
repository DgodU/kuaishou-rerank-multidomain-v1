# 正式全量训练实验对比
 
 ## 数据集口径
 
 - 完整训练日志：`data/raw/KuaiRand-Pure/data`
 - 划分方式：显式 `train + valid + test`；其中标准日志按日期切出 `valid`，随机日志作为最终 `test`
 - 训练口径：保留统一预处理与缓存，取消 checkpoint chain，所有版本均从 scratch 独立训练
 - 特征口径：ADS 家族共享同一份 train-only sequence/hash/SVD 特征缓存，以保证模型对比公平
 - 指标口径：当前正式口径统一使用 `valid_metrics` 与 `test_metrics`，分别对应验证集与最终测试集

 ## 相关汇总文档

 - 历史 25% 数据集版本演进总览：`experiments/v1_v6_25pct_evolution.md`
 - 历史 25% 数据集消融汇总：`experiments/ablation_25pct_all_versions.md`

 ## 版本汇总（Valid + Test）
 
 | 版本 | 保留变体 | Valid AUC | Valid GAUC | Valid LogLoss | Test AUC | Test GAUC | Test LogLoss | 备注 |
 | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
 | V1 Baseline | `v1_baseline_full_train_eval` | 0.6904 | 0.6330 | 0.6367 | 0.5638 | 0.5486 | 0.7116 | LR 基线，显式 test 口径下明显弱于历史内部切分结果 |
 | V2 Sequence | `v2_sequence_full_train_eval` | 0.7651 | 0.6176 | 0.5705 | 0.6775 | 0.5440 | 0.4905 | 轻量序列 + Hash/SVD，valid 仍强，但 test GAUC 明显回落 |
 | baseline_ADS_no_PSRG_PCRG | `baseline_ads_no_psrgpcrg_full_train_eval` | 0.7636 | 0.6072 | 0.5711 | 0.8062 | 0.6899 | 0.5289 | 保留 ADS 主干但去掉 `PSRG/PCRG`，用于量化两模块净增益 |
 | V3 ADS Torch | `v3_ads_full_train_eval` | 0.7664 | 0.6219 | 0.5698 | 0.7920 | 0.6739 | 0.5447 | ADS 基础版，恢复为可重复完成的 scheme A 正式口径 |
 | V4 Transformer ADS | `v4_transformer_ads_full_train_eval` | 0.7665 | 0.6254 | 0.5711 | 0.7925 | 0.6751 | 0.5442 | Transformer 序列建模，当前 ADS 家族中 valid GAUC 最好 |
 | V5 MBCNet ADS | `v5_mbcnet_ads_full_train_eval` | 0.7671 | 0.6222 | 0.5672 | 0.7927 | 0.6729 | 0.5460 | MBCNet 交叉建模，valid AUC 略高但 test 泛化回落 |
 | V6 Multimodal SimTier | `v6_multimodal_simtier_full_train_eval` | 0.7680 | 0.6239 | 0.5668 | 0.7910 | 0.6691 | 0.5462 | 多模态 + SimTier，valid AUC 最高但 test 未转化为 GAUC 提升 |
 
 ## 相比上一阶段的 Test GAUC 变化
 
 - V1 -> V2：GAUC `0.5486 -> 0.5440`（**-0.0046**）
 - V2 -> baseline_ADS_no_PSRG_PCRG：GAUC `0.5440 -> 0.6899`（**+0.1459**）
 - baseline_ADS_no_PSRG_PCRG -> V3：GAUC `0.6899 -> 0.6739`（**-0.0160**）
 - V3 -> V4：GAUC `0.6739 -> 0.6751`（**+0.0011**）
 - V4 -> V5：GAUC `0.6751 -> 0.6729`（**-0.0022**）
 - V5 -> V6：GAUC `0.6729 -> 0.6691`（**-0.0038**）

 ## Valid 侧观察

 - V1 -> V2：GAUC `0.6330 -> 0.6176`，说明即使 `V2` 在显式 `valid` 上仍优于 `V1` 的 AUC/LogLoss，排序泛化并没有同步提升到最终 `test`。
 - 在 ADS 家族内部，`V4` 的 `Valid GAUC=0.6254` 最好，`V6` 的 `Valid AUC=0.7680` 最高。
 - `baseline_ads_no_psrgpcrg` 在 `test` 上明显强于本轮 `V1-V2` 和 `V3-V6`，但在 `valid` 上弱于 `V3-V6`，提示复杂模块与轻量序列特征都存在验证集收益和测试集泛化不一致的问题。
 
 ## 当前结论
 
 - **如果以最终 `test` 为准，当前正式全量实验的最佳 `Test GAUC / AUC` 已不再是 `V2`，而是 `baseline_ads_no_psrgpcrg`**：`GAUC=0.689929`，`AUC=0.806213`。
 - `V2` 在本次显式 `train + valid + test` 口径下，`Valid AUC=0.765068` 仍具竞争力，但 `Test GAUC=0.543982` 明显低于历史内部切分结果，也明显落后于当前 ADS 系列，说明先前优势主要来自不同评估口径。
 - `V1` 在显式随机 `test` 上进一步降到 `Test AUC=0.563789 / GAUC=0.548627`，说明纯 LR 基线对当前随机测试分布泛化很弱。
 - 如果看 `valid`，ADS 家族内部仍然是 `V4/V5/V6` 更强；如果看最终 `test`，则是 `baseline_ads_no_psrgpcrg` 最强，其次是 `V3-V6`。这说明当前版本选择不能只看单一验证面，需要同时跟踪 `valid + test`。
