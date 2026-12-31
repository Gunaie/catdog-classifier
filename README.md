# 猫狗图像分类器（PyTorch + Tkinter 工程化版）

一个完整的猫狗图像二分类项目：数据体检 → 分层划分 → 迁移学习训练 → 测试集评估 → Tkinter 图形界面预测。训练侧用 ResNet18 迁移学习对比从零训练的简单 CNN，界面侧支持单图与整目录批量预测。

## 快速开始

```powershell
uv sync                      # 安装依赖（Py3.12 + torch cu126）
uv run python -m src.validate_data --data-root dataset   # 数据集体检
uv run python -m src.train --data-root dataset --model resnet18 --epochs 15
uv run python -m src.evaluate --ckpt models/best_resnet18.pth
uv run python -m src.app     # 图形界面
```

也可以直接双击 `run_train.bat`（训练全流程）与 `run_gui.bat`（界面）。

## 数据集从哪里来

没有现成数据时，脚本会从微软官方托管的 Kaggle *Dogs vs Cats* 原版压缩包整理出 `dataset/cat`、`dataset/dog`：

```powershell
curl.exe -L -o "$env:TEMP\kagglecatsanddogs_5340.zip" `
  "https://download.microsoft.com/download/3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip"

uv run python tools/prepare_dataset.py --zip "$env:TEMP\kagglecatsanddogs_5340.zip" `
  --cat-count 4005 --dog-count 4023 --max-side 320 --format png
```

脚本会过滤损坏图片、跨类别 md5 去重、按最长边缩放并转成 PNG，共 8028 张（4005 猫 / 4023 狗）。


## 实测结果（4005 猫 / 4023 狗，分层 8:1:1，测试集 802 张）

| 模型 | 输入 | 参数量 | 验证集 | 测试集 | F1 | AUC |
| --- | --- | --- | --- | --- | --- | --- |
| SimpleCNN（从零训练的对照基线，10 epoch） | 128 | 4.20 M | 73.32% | 74.31% | 74.07 | 0.8061 |
| ResNet18（ImageNet 迁移，3 冻结 + 12 微调） | 224 | 11.18 M | 99.50% | 99.00% | 99.00 | 0.9995 |

ResNet18 在测试集只错 8 张，其中 6 张是黑白/低饱和度的狗被判成猫，另有 1 张猫咪线稿，说明模型对毛色纹理依赖偏重。
图表：`reports/`（resnet18：混淆矩阵 / ROC / 错例题图 / Grad-CAM）、`reports/baseline/`（simplecnn 对照）。

## 目录结构

```
dataset/cat, dataset/dog      # 原始数据（每类一个文件夹）
data/split.json               # 固化 8:1:1 分层划分（训练/评估/GUI 同源）
src/config.py                 # 路径与超参默认值
src/validate_data.py          # 体检：数量/格式/损坏图/尺寸/重复图
src/dataset.py                # transform、分层划分、Dataset、DataLoader
src/models.py                 # resnet18 / resnet34 / simplecnn 工厂
src/engine.py                 # 单轮训练与评估
src/train.py                  # 两阶段迁移、AMP、余弦退火、早停、bundle 存档
src/evaluate.py               # Acc/P/R/F1/AUC + 混淆矩阵 + ROC + 错例网格
src/gradcam.py                # Grad-CAM 热力图
src/predictor.py              # 推理核心（单图/批量/TTA）
src/app.py                    # Tkinter 界面
models/                       # best_*.pth / last_*.pth（bundle 自描述格式）
reports/                      # 评估图表与 metrics.json
logs/                         # 训练日志、metrics.csv
```

## 模型文件格式（bundle）

`torch.save` 保存的不再是裸 `state_dict`，而是包含 `model_name / arch / img_size / class_names / metrics / config` 的字典，因此界面无需硬编码网络结构，换模型只换文件。

```python
from src.predictor import CatDogPredictor
p = CatDogPredictor("models/best_resnet18.pth")
print(p.predict("some.jpg"))   # {'ok': True, 'label': 'cat', 'prob': 0.97, ...}
```

## 常用参数

```powershell
# 小样本快速验证流程（先跑通再全量）
uv run python -m src.train --subset 0.1 --epochs 1 --freeze-epochs 0

# 纯 CPU 或离线环境：不加载预训练权重
uv run python -m src.train --no-pretrained --device cpu --batch-size 32

# 对照基线 SimpleCNN（128 输入）
uv run python -m src.train --model simplecnn --img-size 128 --epochs 10
```

## 预训练权重（本机网络受限时的处理）

`torchvision` 默认从 `download.pytorch.org` 拉权重，本机该域名不可达。项目内置 ModelScope 镜像引导脚本，一条命令落地本地权重（已验证与 torchvision 结构 122/122 参数完全匹配）：

```powershell
uv run python tools/fetch_pretrained.py --arch resnet18   # -> weights/resnet18_imagenet.pth
uv run python tools/fetch_pretrained.py --arch resnet34
```

`src/models.py` 会优先使用 `weights/<arch>_imagenet.pth`；若本地没有、官方源也不可达，则打印警告并退回随机初始化继续训练（精度会下降，不会中断）。

## 备注

- 归一化均值/方差与 ImageNet 一致，替换主干时不要改动。
- `split.json` 记录了数据根目录；换数据集会自动重新划分。
- GUI 侧规避了两个常见坑：`Image.ANTIALIAS`（Pillow 10 已移除，改 `LANCZOS`）与 `PhotoImage` 未持引用导致图片空白。
