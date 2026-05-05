# V1 Baseline

## 版本信息

- **版本名**: V1 Baseline
- **阶段目标**: 打通 KuaiRand-Pure 数据读取、特征拼接、训练、验证与评估全链路
- **模型类型**: Logistic Regression
- **任务定义**: 基于曝光样本做 `is_click` 二分类预测
- **场景域建模**: 使用 `tab` 作为基础 domain/context 特征

## 方案思路

当前 baseline 的目标不是直接实现 ADS、Transformer、MBCNet 和多模态模块，而是先建立一个稳定、可复现、可扩展的对照组。

整体思路如下：

1. 从 KuaiRand-Pure 日志中读取曝光样本
2. 使用 `user_id` 拼接用户特征
3. 使用 `video_id` 拼接视频基础特征与视频统计特征
4. 使用 `is_click` 作为监督标签
5. 使用 `tab` 作为场景域特征，体现多场景信息
6. 对数值特征做缺失值填充和标准化
7. 对类别特征做缺失值填充和 One-Hot 编码
8. 使用 Logistic Regression 训练二分类模型
9. 使用 AUC、GAUC、LogLoss 进行评估

该版本的主要意义是：

- 验证数据读取与 join 逻辑正确
- 提供后续复杂模型的统一对照基线
- 提供可复用的训练与评估入口

## 数据与特征

### 数据来源

- 训练日志: `log_standard_4_08_to_4_21_pure.csv`
- 验证日志: `log_standard_4_22_to_5_08_pure.csv`
- 用户特征: `user_features_pure.csv`
- 视频基础特征: `video_features_basic_pure.csv`
- 视频统计特征: `video_features_statistic_pure.csv`

### 当前标签

- `is_click`

### 当前场景域字段

- `tab`

### 已配置数值特征

- `follow_user_num`
- `fans_user_num`
- `friend_user_num`
- `register_days`
- `video_duration`
- `server_width`
- `server_height`
- `counts`
- `show_cnt`
- `show_user_num`
- `play_cnt`
- `play_user_num`
- `play_duration`
- `complete_play_cnt`
- `valid_play_cnt`
- `long_time_play_cnt`
- `short_time_play_cnt`
- `play_progress`
- `like_cnt`
- `follow_cnt`
- `share_cnt`
- `collect_cnt`

### 已配置类别特征

- `user_active_degree`
- `is_lowactive_period`
- `is_live_streamer`
- `is_video_author`
- `follow_user_num_range`
- `fans_user_num_range`
- `friend_user_num_range`
- `register_days_range`
- `video_type`
- `upload_type`
- `visible_status`
- `music_type`
- `tab`

## 数据分析摘要

基于采样分析脚本得到的统计结果：

- `train_log_shape`: `[50000, 19]`
- `valid_log_shape`: `[50000, 19]`
- `user_features_shape`: `[1000, 31]`
- `item_features_basic_shape`: `[50000, 12]`
- `item_features_stat_shape`: `[50000, 52]`
- `dense_feature_count`: `22`
- `categorical_feature_count`: `13`

### 标签分布

- 训练集 `is_click=0`: `28680`
- 训练集 `is_click=1`: `21320`
- 验证集 `is_click=0`: `34397`
- 验证集 `is_click=1`: `15603`

### 训练集场景分布（部分）

- `tab=1`: `40746`
- `tab=0`: `5652`
- `tab=6`: `1603`
- `tab=4`: `1002`
- `tab=2`: `449`

可以看出当前采样下场景分布明显不均衡，后续跨域建模可以重点考虑：

- domain imbalance
- domain-specific representation
- shared + domain-specific parameter design

## 训练配置

- **模型**: Logistic Regression
- **数值特征处理**: `SimpleImputer(strategy="median") + StandardScaler`
- **类别特征处理**: `SimpleImputer(strategy="most_frequent") + OneHotEncoder(handle_unknown="ignore")`
- **类别不平衡处理**: `class_weight=balanced`
- **训练样本数**: `160000`
- **内部评估样本数**: `40000`
- **外部验证样本数**: `50000`

## 实验结果

### Eval Metrics

- **AUC**: `0.744731623724042`
- **GAUC**: `0.6481649894437618`
- **LogLoss**: `0.5959996115163676`

### Valid Metrics

- **AUC**: `0.7388222850933984`
- **GAUC**: `0.6719291737399006`
- **LogLoss**: `0.6613357784232186`

### 特征规模

- **总特征组数**: `34`
- **数值特征数**: `21`
- **类别特征数**: `13`

## 结果解读

这个 baseline 说明当前项目已经具备以下能力：

- 可以稳定读取 KuaiRand-Pure 数据
- 可以完成多表 join
- 可以建立点击率预测任务
- 可以输出推荐常用指标 AUC / GAUC / LogLoss

但该版本仍然属于静态特征学习方案，尚未显式建模：

- 用户行为序列
- 多兴趣结构
- 跨域动态适配
- 高阶显式特征交叉
- 多模态语义兴趣

因此 V1 的意义更多是：

- 工程基线
- 对照组
- 数据链路验证版本

## 当前版本局限

- 没有建模时序行为序列
- 没有建模用户多兴趣
- 没有实现 ADS 风格的 domain-aware 动态表征
- 没有引入 Transformer 兴趣融合
- 没有引入 MBCNet 风格显式特征交叉
- 没有引入 Qwen/SimTier 多模态信息

## 下一版本建议

建议优先进入 V2：序列化 baseline。

优先方向：

1. 构建按 `user_id + time_ms` 排序的历史行为序列
2. 将 `tab` 作为 domain/context 输入到序列模型中
3. 从静态 LR 升级为 embedding + MLP 或 DIN/Transformer 风格的序列模型
4. 保留当前指标体系，严格与 V1 做对比

## 相关输出文件

- 数据分析结果: `outputs/data_analysis.json`
- 基线指标结果: `outputs/baseline_metrics.json`
- 训练配置文件: `configs/baseline.yaml`
