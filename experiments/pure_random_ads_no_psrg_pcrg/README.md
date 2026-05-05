# KuaiRand-Pure Random ADS No-PSRG/PCRG Baseline

## 实验目标

该目录是一套独立 baseline，用于在 `KuaiRand-Pure` 的 random policy 日志上评估去除 `PSRG` 与 `PCRG` 后的 ADS 风格模型。

## 数据与切分

- 数据集：`data/raw/KuaiRand-Pure/data`
- 日志：`log_random_4_22_to_5_08_pure.csv`
- 切分：按 `time_ms` 排序，最后 `25%` 作为 eval
- 目标列：`is_click`

## 模型结构

- 保留 ADS 的目标注意力式用户历史聚合。
- 删除 `PSRG`：不再基于场景生成个性化序列重映射权重/偏置。
- 删除 `PCRG`：不再基于场景生成 private queries。
- 使用当前 item 与 domain 表征构造 target query，对历史 item 序列做 target attention。
- 历史序列最大长度：`300`。

## 特征处理

- 用户特征与物品特征列沿用现有 V3 ADS 配置。
- dense 特征按 train-only 统计量做缺失填充与标准化。
- categorical 特征按 train-only 词表编码，未登录 eval 类别映射到 `0`。
- 序列文本特征沿用 `HashingVectorizer + TruncatedSVD`。
- 重要字段 embedding 维度为 `64`。
- 其他 dense 字段投影维度为 `8`。
- 其他 categorical 字段 embedding 维度为 `16`。

## 运行方式

```bash
python experiments/pure_random_ads_no_psrg_pcrg/train.py \
  --config experiments/pure_random_ads_no_psrg_pcrg/config.yaml \
  --log-file logs/pure_random_ads_no_psrg_pcrg.log
```

## 输出

- 指标：`outputs/pure_random_ads_no_psrg_pcrg_metrics.json`
- checkpoint：`checkpoints/pure_random_ads_no_psrg_pcrg.pt`
