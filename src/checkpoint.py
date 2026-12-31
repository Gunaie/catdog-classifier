"""模型存档格式（bundle）：自描述，推理端无需硬编码网络结构。

bundle = {
  format, model_name, arch{num_classes, dropout}, state_dict,
  class_names, img_size, metrics, config, torch_version, created_at
}
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import torch

from .models import build_model

BUNDLE_FORMAT = "catdog-bundle-v1"


def save_bundle(
    path: Path,
    model: torch.nn.Module,
    model_name: str,
    img_size: int,
    class_names: list[str],
    metrics: dict | None = None,
    config: dict | None = None,
    dropout: float = 0.2,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": BUNDLE_FORMAT,
        "model_name": model_name,
        "arch": {"num_classes": len(class_names), "dropout": dropout},
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "class_names": list(class_names),
        "img_size": img_size,
        "metrics": metrics or {},
        "config": config or {},
        "torch_version": torch.__version__,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    torch.save(payload, path)
    return path


def read_bundle(path: str | Path, map_location="cpu") -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"模型文件不存在: {path}")
    try:
        bundle = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # 旧版 torch 无 weights_only 参数
        bundle = torch.load(path, map_location=map_location)

    if not isinstance(bundle, dict) or bundle.get("format") != BUNDLE_FORMAT:
        raise ValueError(
            f"{path} 不是本项目的 bundle 格式（可能是只保存了 state_dict 的旧权重），请重新训练生成"
        )
    return bundle


def build_from_bundle(bundle: dict) -> torch.nn.Module:
    arch = bundle.get("arch", {})
    model = build_model(
        bundle["model_name"],
        num_classes=arch.get("num_classes", len(bundle.get("class_names", ["cat", "dog"]))),
        pretrained=False,
        dropout=arch.get("dropout", 0.2),
        img_size=int(bundle.get("img_size", 224)),
    )
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    return model


def load_model(path: str | Path, device: torch.device | str = "cpu"):
    """返回 (model, bundle)，model 已 eval 并搬到 device。"""
    bundle = read_bundle(path)
    model = build_from_bundle(bundle)
    model.to(device).eval()
    return model, bundle
