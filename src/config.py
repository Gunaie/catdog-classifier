"""全局配置：路径、类别、预处理常量与训练默认超参（唯一配置源）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---- 目录 ----
DATA_DIR = ROOT / "dataset"
SPLIT_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
LOGS_DIR = ROOT / "logs"

SPLIT_FILE = SPLIT_DIR / "split.json"
CKPT_BEST = MODELS_DIR / "best_{model}.pth"
CKPT_LAST = MODELS_DIR / "last_{model}.pth"

# ---- 类别（顺序即标签索引，与 ImageFolder 的字母序一致）----
CLASS_NAMES = ["cat", "dog"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# ---- 预处理常量（必须与 ImageNet 预训练权重一致）----
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
DEFAULT_IMG_SIZE = 224

SUPPORTED_MODELS = ["resnet18", "resnet34", "simplecnn"]

# 无需迁移学习的模型（无 pretrained 权重、无冻结阶段）
SCRATCH_MODELS = {"simplecnn"}


@dataclass
class TrainConfig:
    """训练超参默认值，CLI 参数会覆盖。"""

    model: str = "resnet18"
    data_root: str = str(DATA_DIR)
    epochs: int = 15
    freeze_epochs: int = 3
    batch_size: int = 64
    img_size: int = DEFAULT_IMG_SIZE
    lr: float = 3e-4
    lr_head: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    patience: int = 3
    subset: float = 1.0
    seed: int = 42
    num_workers: int = 4
    amp: bool = True
    device: str = "auto"
    val_ratio: float = 0.1
    test_ratio: float = 0.1

    extra: dict = field(default_factory=dict)


def ensure_dirs() -> None:
    for d in (SPLIT_DIR, MODELS_DIR, REPORTS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)

