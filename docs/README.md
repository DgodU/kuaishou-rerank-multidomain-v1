# 文档目录

本目录存放面向 GitHub 发布和项目复现的说明文档。

## 文档索引

- **`MODELS.md`**：V1~V6 模型版本演进、核心模块和代码入口。
- **`DATA.md`**：KuaiRand-1K 主结果口径、KuaiRand-Pure 补充实验口径、数据文件、字段和发布注意事项。
- **`REPRODUCIBILITY.md`**：环境安装、配置路径、训练命令和常见问题。
- **`GITHUB_CHECKLIST.md`**：上传 GitHub 前的文件、路径、数据和结果检查清单。

## 推荐阅读顺序

1. `../README.md`
2. `MODELS.md`
3. `DATA.md`
4. `REPRODUCIBILITY.md`
5. `../experiments/README.md`
6. `GITHUB_CHECKLIST.md`

## 与实验文档的关系

- `docs/` 偏向项目说明、数据说明、模型说明和复现说明。
- `experiments/` 偏向具体实验记录、指标对比、消融结论和版本迭代过程。

如果你只想快速了解项目，请先读根目录 `README.md`。如果你想理解 README 中的主结果，请重点阅读 `MODELS.md`、`DATA.md` 和 `experiments/comparison.md`。如果你想在本地运行代码，请重点阅读 `REPRODUCIBILITY.md`。
