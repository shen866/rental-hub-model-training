# Rental Hub 模型训练

这里维护数据准备、样本标注、训练、评估与权重导出。工作表分流使用 [664 张 sheet 的训练与评估数据](sheet-routing/README.md)，字段映射使用 [243 条列标注](import-columns/README.md)。公开原件的来源与 SHA-256 随数据保存，仓库只收录脱敏特征。

## 独立训练

在本仓库根目录使用 Python 3.12。Git 中包含训练输入、依赖版本、基线快照和本轮评估结果。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python sheet-routing/train.py
.venv/bin/python import-columns/train.py
.venv/bin/python export_models.py weights-v1.json
```

两个训练脚本可分别运行。导出命令把两个模型的词表、IDF、线性权重、分类标签和决策阈值写入一个版本化 JSON。将新文件放入使用端的 `scripts/import-models/weights-v1.json` 后，可从本仓库运行以下命令检查 Node 与 Python 预测是否一致。

```sh
.venv/bin/python verify_export.py /path/to/rental-hub/scripts/import-models/predict.cjs
```

## 更新规则对照

常规训练直接使用随仓库保存的数据。更新样本或产品规则时，先在指定的 rental-hub 版本执行 `pnpm --filter @rental-hub/api build`，再执行以下命令。它读取产品 OpenAPI 字段契约，调用已构建的规则生成字段基线和 sheet 输入。28 张公开原表和 4 张青禾原表使用收集时验证的脱敏快照。重新采集公开原件的命令见[工作表分流说明](sheet-routing/README.md)。

```sh
.venv/bin/python refresh_baselines.py /path/to/rental-hub
```

## 复杂布局抽取实验

[分区公寓表与横向租约表对照](layout-benchmark/README.md)逐条比较规则、规则加小模型、再加本地 LLM 能否读对记录数、字段、原值及标题和值的源坐标。
