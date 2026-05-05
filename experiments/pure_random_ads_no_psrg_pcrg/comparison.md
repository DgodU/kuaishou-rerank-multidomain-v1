# Pure Random ADS No-PSRG/PCRG 对比记录

## 实验目标

构建一个新的基线版本：

- 数据集：`KuaiRand-Pure`
- 日志：`log_random_4_22_to_5_08_pure.csv`
- 划分方式：按 `time_ms` 时间切分，后 `25%` 作为 `eval`
- 模型：ADS 风格简化版
- 删除模块：`PSRG`、`PCRG`
- 序列长度：`300`
- 特征策略：当前版本中 `dense` 使用与 `v1-v6` 一致的标准化处理，`categorical` 使用 train-only target encoding，仅关键 ID 保留 embedding
- 新增显示交叉：引入基于用户近期行为窗口的显式交叉特征

## 当前版本说明

该版本位于：

- `experiments/pure_random_ads_no_psrg_pcrg/model.py`
- `experiments/pure_random_ads_no_psrg_pcrg/train.py`
- `experiments/pure_random_ads_no_psrg_pcrg/config.yaml`

## 与已有版本的主要差异

| 项目 | 现有 ADS 系列 | 本版本 |
| --- | --- | --- |
| 数据日志 | 主要使用 `standard` log | 使用 `random policy` log |
| eval 划分 | 多为 `20%` 时间切分 | `25%` 时间切分 |
| 序列长度 | 常见为 `30` | `300` |
| PSRG | 保留 | 删除 |
| PCRG | 保留 | 删除 |
| 特征表达 | 统一 `base_feat` + ADS 特征 | 仅关键 ID embedding + tabular 直接输入 + 简化 ADS 聚合 |
| 显式交叉 | 较少使用人工近期交叉 | 增加用户近期窗口统计与用户×近期行为交叉 |
| 优化目标 | 原有主线对比 | 新基线验证 `random policy` 下的简化 ADS 能力 |

## 新增交叉特征设计

本轮为基线版本新增了一组显式显示交叉特征，目标不是盲目堆组合，而是优先补足“用户静态强度 × 近期兴趣状态”的可解释信号。

### 近期窗口统计

使用两个近期窗口：`20`、`50`。

每条样本都会基于用户在当前时刻之前的历史行为，构造如下窗口统计：

- `recent_{window}_impression_count`
- `recent_{window}_click_count`
- `recent_{window}_click_rate`
- `recent_{window}_unique_item_count`
- `recent_{window}_unique_tab_count`
- `recent_{window}_same_tab_count`
- `recent_{window}_same_tab_click_count`
- `recent_{window}_same_item_count`

这些特征能够分别覆盖：

- 用户近期活跃度
- 用户近期点击意愿
- 用户近期内容多样性
- 用户当前场景偏好强度
- 用户对当前目标 item 的重复曝光痕迹

### 用户 × 近期行为交叉

在窗口统计之上，进一步构造了以下交叉：

- `cross_follow_recent_{window}_impression`
- `cross_fans_recent_{window}_click`
- `cross_register_recent_{window}_unique_item`
- `cross_friend_recent_{window}_same_tab`
- `cross_follow_recent_{window}_same_tab_click`

设计动机：

- `follow_user_num`、`fans_user_num`、`friend_user_num`、`register_days` 代表用户成熟度或社交强度
- 近期窗口统计代表用户在当前时刻附近的兴趣状态
- 二者相乘后，可以让模型更容易学到“高活跃用户近期偏好是否更稳定”“老用户近期是否收敛到某个 tab”等模式

### 为什么不用更重的稀疏离散交叉

这次没有直接加入大量离散枚举交叉，比如：

- `user_active_degree × tab × video_type`
- `follow_user_num_range × recent_tab_mode`

原因是这些交叉在 random policy 数据上更容易变得稀疏、训练不稳定，而且会迅速抬高 embedding 表规模。当前版本优先采用数值型近期交叉，收益更稳定，也更容易做消融。

## 当前运行记录

最近四次核心运行结果如下：

- 四次运行都成功识别到 `cuda`
- 四次运行都成功读取 `log_random_4_22_to_5_08_pure.csv`
- 四次运行都成功完成 merged frame 构建
- 前两次运行采用时间比例切分：
  - `train_rows=889544`
  - `eval_rows=296515`
- 第三次和第四次运行采用周切分：`前三周 train + 最后一周 eval`
  - `train_rows=889544`
  - `eval_rows=296515`
- 四次运行都成功完成序列构建与 `HashingVectorizer + SVD`
- 原始版本模型初始化：
  - `feature_dim=1435`
  - `dense_emb_dim=672`
  - `cat_emb_dim=496`
  - `ads_feature_dim=196`
- 加入显式交叉后的版本模型初始化：
  - `feature_dim=2427`
  - `dense_emb_dim=1664`
  - `cat_emb_dim=496`
  - `ads_feature_dim=196`
- 瘦身交叉 + 周切分版本模型初始化：
  - `feature_dim=1371`
  - `dense_emb_dim=704`
  - `cat_emb_dim=400`
  - `ads_feature_dim=196`
- 最新轻量 tabular 直连版本模型初始化：
  - `feature_dim=306`
  - `dense_input_dim=26`
  - `cat_input_dim=13`
  - `ads_feature_dim=196`
- 四次运行均成功完成完整训练
- 指标文件已生成：`outputs/pure_random_ads_no_psrg_pcrg_metrics.json`

## Bug 修复记录

首次运行在评估阶段失败，报错为：

```text
TypeError: can't convert cuda:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first.
```

失败位置：

- 文件：`experiments/pure_random_ads_no_psrg_pcrg/train.py`
- 函数：`predict`
- 原因：`batch["user"]` 在 GPU 上，直接传给 `np.asarray(...)` 导致报错

修复方式：

- 将 `batch["user"]` 改为先 `.detach().cpu().numpy()` 再参与评估
- 修复后重新运行，训练已成功完成

## 当前结论

- 数据链路已经基本打通。
- 该版本不是数据读取失败，也不是模型结构失败。
- 当前版本已经完成四轮正式训练并成功产出指标。
- 在 `Pure random policy` 设定下，该简化 ADS 基线能够稳定收敛。
- 大量显式交叉会提升 `AUC / LogLoss`，但会明显损伤 `GAUC`。
- 在更严格的特征筛选与降维后，`feature_dim` 明显下降，`GAUC` 相比“大交叉版本”有所恢复。
- 最新一版进一步取消了非关键 tabular embedding，改为 `v1-v6` 同款 `dense 标准化 + categorical target encoding`，总维度降到 `306`。
- 这一版在更低维度下拿到 `GAUC=0.632152`、`LogLoss=0.410638`，说明“只保留关键 ID embedding + 将 tabular 当连续特征输入”的方向是可行的。
- 但在当前结果下，`GAUC` 仍略低于最初的无交叉时间切分版本，也略低于上一版周切分瘦身版本。
- 这说明“少量高相关短期交叉”方向是对的，但“周切分”和“25% 时间切分”本身口径不同，且 tabular 压缩仍可能带来一定用户粒度排序损失，不能只按单一数值做简单强弱判断。

## 正式指标

| 版本 | Eval AUC | Eval GAUC | Eval LogLoss | 状态 |
| --- | ---: | ---: | ---: | --- |
| Pure Random ADS No-PSRG/PCRG | 0.750741 | 0.637607 | 0.411482 | Completed |
| Pure Random ADS No-PSRG/PCRG + Recent Cross | 0.755500 | 0.630520 | 0.408272 | Completed |
| Pure Random ADS No-PSRG/PCRG + Slim Cross + Week Holdout | 0.751471 | 0.633757 | 0.411412 | Completed |
| Pure Random ADS No-PSRG/PCRG + V1-V6 Tabular Preprocess + ID Embedding Only | 0.753313 | 0.632152 | 0.410638 | Completed |

## 两版差异汇总

### 相对原始版本

| 项目 | 无显式交叉 | 加入显式交叉 | 变化 |
| --- | ---: | ---: | ---: |
| Feature Dim | 1435 | 2427 | +992 |
| Dense Emb Dim | 672 | 1664 | +992 |
| Eval AUC | 0.750741 | 0.755500 | +0.004759 |
| Eval GAUC | 0.637607 | 0.630520 | -0.007086 |
| Eval LogLoss | 0.411482 | 0.408272 | -0.003210 |

解读：

- 显式交叉带来了更大的表征容量。
- 它提升了全局区分能力，表现为 `AUC` 上升。
- 它也提升了整体概率拟合，表现为 `LogLoss` 下降。
- 但它损伤了用户粒度排序表现，表现为 `GAUC` 下降。
- 这说明当前交叉更偏全局统计，而不够“user-specific”。

### 四版结果总览

| 项目 | 原始版本 | 大交叉版本 | 瘦身交叉 + 周切分版本 | 轻量 Tabular 直连版本 |
| --- | ---: | ---: | ---: | ---: |
| Feature Dim | 1435 | 2427 | 1371 | 306 |
| Dense Emb Dim / Input Dim | 672 | 1664 | 704 | 26 |
| Cat Emb Dim / Input Dim | 496 | 496 | 400 | 13 |
| Eval AUC | 0.750741 | 0.755500 | 0.751471 | 0.753313 |
| Eval GAUC | 0.637607 | 0.630520 | 0.633757 | 0.632152 |
| Eval LogLoss | 0.411482 | 0.408272 | 0.411412 | 0.410638 |

解读：

- 大交叉版本容量最大，但 `GAUC` 最差。
- 瘦身交叉 + 周切分版本已经把容量压回到接近原始版本。
- 瘦身后 `GAUC` 从 `0.630520` 回升到 `0.633757`，说明精简方向有效。
- 瘦身后 `AUC` 仍略高于原始版本，说明保留的短期交叉仍有增益。
- 第四版将 tabular 特征从 embedding 进一步压缩为直接连续输入，`feature_dim` 从 `1371` 大幅降到 `306`。
- 第四版在更低维度下保住了不错的 `AUC/LogLoss`，但 `GAUC` 比第三版略低，说明部分 tabular embedding 容量的移除对用户粒度排序有轻微影响。
- 第三版和第四版都使用周切分口径，因此这两版的直接比较更有参考价值。

## 训练过程摘要

### 无显式交叉版本

| Epoch | Train Loss | Eval AUC | Eval GAUC | Eval LogLoss |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.442272 | 0.730324 | 0.579108 | 0.422103 |
| 2 | 0.416592 | 0.739711 | 0.608072 | 0.418466 |
| 3 | 0.408340 | 0.747376 | 0.625080 | 0.413323 |
| 4 | 0.401733 | 0.751192 | 0.634581 | 0.418916 |
| 5 | 0.396286 | 0.751825 | 0.634704 | 0.410476 |
| 6 | 0.391638 | 0.751312 | 0.635523 | 0.411324 |
| 7 | 0.387309 | 0.750741 | 0.637607 | 0.411482 |
| 8 | 0.384368 | 0.750577 | 0.636228 | 0.412808 |

说明：

- 按当前训练脚本，模型选择更偏向 `GAUC` 最优阶段。
- 最优 `GAUC` 出现在 `epoch 7`。
- 最优 `AUC` 出现在 `epoch 5`。

### 加入显式交叉版本

| Epoch | Train Loss | Eval AUC | Eval GAUC | Eval LogLoss |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.427058 | 0.736895 | 0.552698 | 0.417868 |
| 2 | 0.411221 | 0.748502 | 0.591849 | 0.414146 |
| 3 | 0.404188 | 0.754456 | 0.619459 | 0.411050 |
| 4 | 0.399308 | 0.756487 | 0.622582 | 0.408140 |
| 5 | 0.395783 | 0.756574 | 0.626352 | 0.408148 |
| 6 | 0.392736 | 0.755500 | 0.630520 | 0.408272 |
| 7 | 0.390120 | 0.754711 | 0.629218 | 0.409321 |
| 8 | 0.388176 | 0.753323 | 0.628059 | 0.410701 |

说明：

- 交叉版本最优 `GAUC` 出现在 `epoch 6`。
- 交叉版本最优 `AUC` 出现在 `epoch 5`。
- 交叉版本最终保存结果为 `epoch 6` 对应指标：`AUC=0.755500, GAUC=0.630520, LogLoss=0.408272`。

### 瘦身交叉 + 周切分版本

| Epoch | Train Loss | Eval AUC | Eval GAUC | Eval LogLoss |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.434243 | 0.727348 | 0.538099 | 0.424446 |
| 2 | 0.414201 | 0.744056 | 0.587879 | 0.415049 |
| 3 | 0.405829 | 0.750369 | 0.610796 | 0.413143 |
| 4 | 0.399920 | 0.753733 | 0.622594 | 0.409481 |
| 5 | 0.395621 | 0.754362 | 0.627965 | 0.408489 |
| 6 | 0.391699 | 0.753690 | 0.631812 | 0.409177 |
| 7 | 0.388071 | 0.752770 | 0.631231 | 0.410586 |
| 8 | 0.385511 | 0.751471 | 0.633757 | 0.411412 |

说明：

- 瘦身交叉 + 周切分版本最优 `GAUC` 出现在 `epoch 8`。
- 瘦身交叉 + 周切分版本最优 `AUC` 出现在 `epoch 5`。
- 当前最终保存结果为最后一轮对应指标：`AUC=0.751471, GAUC=0.633757, LogLoss=0.411412`。

### 轻量 Tabular 直连版本

| Epoch | Train Loss | Eval AUC | Eval GAUC | Eval LogLoss |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.437064 | 0.729446 | 0.555718 | 0.427092 |
| 2 | 0.412330 | 0.745619 | 0.592139 | 0.417682 |
| 3 | 0.403682 | 0.751042 | 0.614361 | 0.410701 |
| 4 | 0.397615 | 0.754882 | 0.625550 | 0.408632 |
| 5 | 0.392171 | 0.755143 | 0.628709 | 0.408423 |
| 6 | 0.386382 | 0.754022 | 0.630094 | 0.409314 |
| 7 | 0.380447 | 0.753313 | 0.632152 | 0.410638 |
| 8 | 0.376418 | 0.751896 | 0.631710 | 0.412715 |

说明：

- 该版本使用 `v1-v6` 同款 tabular 预处理：`dense` 标准化、`categorical` train-only target encoding。
- 仅 `item/domain/history item` 等关键 ID 保留 embedding，其余 tabular 特征直接作为连续输入送入 MLP。
- 最优 `GAUC` 出现在 `epoch 7`。
- 最优 `AUC` 出现在 `epoch 5`。
- 当前最终保存结果为 `epoch 7` 对应指标：`AUC=0.753313, GAUC=0.632152, LogLoss=0.410638`。

## 后续待补充

- 与 `V3 ADS`、`V4/V5/V6` 在 `Pure` 数据上的结果做并列比较
- 继续筛选更偏用户粒度的交叉特征，以避免 `GAUC` 下降
- 尝试缩小交叉集合，仅保留 `same_tab`、`same_tab_click`、`click_rate` 等更贴近短期兴趣的信号
- 进一步排查 `OMP_NUM_THREADS` 环境告警，并结合更大的 `batch_size/num_workers` 继续提升吞吐

## 当前待运行配置

当前实验目录中的最新配置已经完成实际运行：

- 数据切分改为：`前三周 train + 最后一周 eval`
- 新增交叉仅保留：`window=20`
- 近期特征仅保留：`click_rate`、`same_tab_count`、`same_tab_click_count`、`same_item_count`
- 显式交叉仅保留：`cross_follow_recent_20_same_tab_click`
- `dense` 特征改为与 `v1-v6` 一致的标准化输入
- `categorical` 特征改为与 `v1-v6` 一致的 train-only target encoding
- 非关键 tabular 特征不再做 embedding，仅保留 `item/domain/history item` 等关键 ID embedding
- 当前运行日志：`logs/pure_random_ads_no_psrg_pcrg_rerun_20260427_2136.log`

该版本已经完成训练，正式指标见上文四版对照表。
