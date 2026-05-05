# 数据说明

本文档说明本项目使用的数据文件、主要字段、样本构造方式和 GitHub 发布注意事项。

## 数据来源

本项目使用 KuaiRand-Pure 数据集，面向短视频推荐场景中的 CTR 预估与多域重排任务。

由于原始数据文件较大，且需要遵守原数据集分发协议，本仓库不直接包含：

- 原始 CSV 数据文件
- 处理后数据子集
- 特征缓存文件
- 训练日志
- 模型 checkpoint
- 预测结果大文件

请读者自行获取 KuaiRand-Pure 数据，并将其放置到本地配置指定目录。

## 推荐目录结构

```text
data/
└── raw/
    └── KuaiRand-Pure/
        └── data/
            ├── log_standard_4_08_to_4_21_pure.csv
            ├── log_standard_4_22_to_5_08_pure.csv
            ├── log_random_4_22_to_5_08_pure.csv
            ├── user_features_pure.csv
            ├── video_features_basic_pure.csv
            └── video_features_statistic_pure.csv
```

如果使用其他目录，请修改配置文件中的 `data.root_dir`。

## 核心数据文件

| 文件 | 用途 |
| --- | --- |
| `log_standard_4_08_to_4_21_pure.csv` | 主要训练日志 |
| `log_standard_4_22_to_5_08_pure.csv` | standard test 日志 |
| `log_random_4_22_to_5_08_pure.csv` | random test 日志，用于检验分布外泛化 |
| `user_features_pure.csv` | 用户侧静态特征 |
| `video_features_basic_pure.csv` | 视频侧基础特征 |
| `video_features_statistic_pure.csv` | 视频侧统计特征 |

## 主要任务定义

当前主要任务为二分类 CTR 预估：

- **目标字段**：`is_click`
- **用户字段**：`user_id`
- **物料字段**：`video_id`
- **场景域字段**：`tab`
- **时间字段**：`time_ms`

## 特征类型

### Dense 特征

常见 dense 特征包括用户关注数、粉丝数、注册天数、视频时长、播放统计、互动统计等。

示例：

```text
follow_user_num
fans_user_num
friend_user_num
register_days
video_duration
show_cnt
play_cnt
like_cnt
share_cnt
collect_cnt
```

### Categorical 特征

常见 categorical 特征包括用户活跃度、视频类型、上传类型、音乐类型、场景域等。

示例：

```text
user_active_degree
is_lowactive_period
is_live_streamer
is_video_author
video_type
upload_type
music_type
tab
```

### 序列字段

V2 之后会基于用户历史日志构造序列上下文。核心思想是按 `user_id` 分组，并按 `time_ms` 排序，为每条样本收集其发生时间之前的历史行为。

预处理后的 PyTorch 样本通常包含：

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `base_feat` | `[B, base_dim]` | 表格特征、类别编码、序列文本 embedding 等拼接后的基础特征 |
| `seq_stats` | `[B, seq_dim]` | 历史长度、历史点击率、时间间隔、域匹配等序列统计 |
| `cur_item_idx` | `[B]` | 当前候选视频的 embedding index |
| `cur_domain_idx` | `[B]` | 当前场景域的 embedding index |
| `hist_item_idx` | `[B, L]` | 历史视频 embedding index 序列 |
| `hist_click` | `[B, L]` | 历史点击标签序列 |
| `hist_mask` | `[B, L]` | 历史有效位置 mask |
| `label` | `[B]` | 当前样本点击标签 |
| `user` | `[B]` | 用户 id，用于 GAUC 分组 |

其中 `L` 由配置中的 `sequence.max_seq_len` 控制。

## 历史序列文本 embedding

V2 及后续版本中，项目会将序列上下文转换为文本 token，再做 Hash/SVD 表示。

典型 token 包括：

```text
cur_tab_*
cur_vid_*
h_vid_*
h_tab_*
h_clk_1
```

处理流程：

```text
sequence tokens
  -> HashingVectorizer
  -> sparse hash vector
  -> TruncatedSVD
  -> dense sequence embedding
```

该特征会拼入 `base_feat`，供 V2 MLP 或后续 PyTorch 模型使用。

## V6 多模态 item 矩阵

V6 会额外使用 item 相关文本/类别字段构建 item 级多模态语义矩阵。

默认字段：

```text
tag
music_id
music_type
video_type
upload_type
```

处理流程：

```text
item text fields
  -> field-aware tokens
  -> HashingVectorizer
  -> TruncatedSVD
  -> item multimodal matrix
  -> nn.Embedding
```

在模型前向中，V6 会比较当前 item 与历史 item 的语义相似度，并形成额外的多模态兴趣特征。

## 评估口径

当前主要结果使用三类评估口径：

- **Valid**：从训练日志中按时间切分出的内部验证集。
- **Standard Test**：来自 standard 日志的外部测试集。
- **Random Test**：来自 random 日志的外部测试集，用于观察分布变化下的泛化能力。

主要指标：

- **AUC**：全局二分类排序能力。
- **GAUC**：按用户分组加权的排序能力。
- **LogLoss**：概率预测误差，越低越好。

## 数据发布注意事项

上传 GitHub 前请确认：

- **不要提交 `data/` 目录**。
- **不要提交 `outputs/` 中的大文件或隐私相关预测结果**。
- **不要提交 `logs/` 中包含本地绝对路径、机器信息或完整训练记录的大日志**。
- **不要提交 `checkpoints/` 中的模型权重，除非明确希望发布权重且有足够空间与授权**。
- **配置文件中的本地绝对路径需要在 README 中说明应自行替换**。
