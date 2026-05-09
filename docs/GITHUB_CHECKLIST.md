# GitHub 上传前检查清单

本文档用于在首次上传或公开仓库前做快速自检。

## 必查文件

- **README.md**：项目目标、模型版本、快速开始和实验结果是否清晰。
- **requirements.txt**：依赖版本是否能安装。
- **docs/MODELS.md**：模型演进和代码入口是否完整。
- **docs/DATA.md**：数据来源、放置方式和不随仓库发布的说明是否明确。
- **docs/REPRODUCIBILITY.md**：复现命令和配置修改说明是否可执行。
- **experiments/README.md**：实验文档导航是否准确。
- **.gitignore**：是否忽略数据、日志、输出、模型权重和缓存文件。

## 不建议提交的内容

请确认以下目录或文件不会被提交：

```text
data/
outputs/
logs/
checkpoints/
nohup.out
*.pt
*.pth
*.ckpt
*.pkl
*.joblib
__pycache__/
```

## 本地路径检查

配置文件和历史脚本中可能包含本地绝对路径，例如：

```text
/root/autodl-tmp/...
```

公开前建议：

- **README 中说明需要自行修改路径**。
- **不要把本地日志完整提交**。
- **如果希望配置开箱即用，可另行提供相对路径版本配置**。

## 数据授权检查

- **不要上传 KuaiRand-1K、KuaiRand-Pure 或任何处理后可还原样本的数据**。
- **不要上传处理后可还原用户/物料信息的数据**。
- **引用数据集时遵守原数据集协议和引用要求**。

## 实验结果检查

- **确认指标表来源**：最好能追溯到 `outputs/*.json` 或实验记录。
- **注明评估口径**：Eval、Valid、Standard Test、Random Test 的来源要明确。
- **注明不可完全复现因素**：硬件、随机种子、依赖版本、数据路径和缓存策略都可能影响结果。

## 推荐上传步骤

```bash
git status
```

检查待提交文件，确认没有大文件或私有文件。

```bash
git add README.md docs/ experiments/ configs/ src/ scripts/ requirements.txt changelog.md question.md .gitignore
```

提交：

```bash
git commit -m "docs: prepare project documentation for GitHub release"
```

如果你还没有选择开源协议，建议先不要添加 `LICENSE`，或根据你的发布目的选择合适协议后再提交。
