"""Grad-CAM：可视化模型关注的区域，用于误差分析与调优参考。

用法：uv run python -m src.gradcam --ckpt models/best_resnet18.pth --per-class 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .checkpoint import build_from_bundle, read_bundle
from .config import REPORTS_DIR, SPLIT_FILE, ensure_dirs
from .dataset import load_split
from .predictor import pick_device


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self.handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inputs, output):
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()

    def __call__(self, tensor: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(tensor)
        index = int(logits.argmax(dim=1).item()) if class_idx is None else class_idx
        logits[0, index].backward()

        assert self.activations is not None and self.gradients is not None
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1).relu()[0].cpu().numpy()
        cam -= cam.min()
        cam /= cam.max() + 1e-8
        self.model.zero_grad(set_to_none=True)
        return cam, index


def _target_layer(model: torch.nn.Module):
    if hasattr(model, "layer4"):
        return model.layer4[-1]
    if hasattr(model, "conv2"):
        return model.conv2
    raise ValueError("当前模型没有可用的 Grad-CAM 目标层")


def main() -> int:
    parser = argparse.ArgumentParser(description="Grad-CAM 热力图")
    parser.add_argument("--ckpt", default="models/best_resnet18.pth")
    parser.add_argument("--split-file", default=str(SPLIT_FILE))
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--out-dir", default=str(REPORTS_DIR / "gradcam"))
    args = parser.parse_args()

    ensure_dirs()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = read_bundle(args.ckpt)
    model = build_from_bundle(bundle).to(pick_device()).eval()
    img_size = int(bundle.get("img_size", 224))
    class_names = bundle.get("class_names", ["cat", "dog"])

    from .dataset import build_transforms

    _, eval_tf = build_transforms(img_size)
    payload = load_split(Path(args.split_file))
    data_root = Path(payload["meta"]["data_root"])

    from PIL import Image, ImageOps

    plt_mod = __import__("matplotlib")
    plt_mod.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    cam_tool = GradCAM(model, _target_layer(model))
    device = next(model.parameters()).device

    figure, axes = plt.subplots(len(class_names), args.per_class * 2, figsize=(args.per_class * 5, 5.4), dpi=140)
    for row, cls in enumerate(class_names):
        samples = [s for s in payload["samples"] if s["split"] == "test" and s["label"] == row][: args.per_class]
        for col, sample in enumerate(samples):
            path = data_root / sample["path"]
            with Image.open(path) as im:
                image = im.convert("RGB")
            tensor = eval_tf(image).unsqueeze(0).to(device)
            cam, predicted = cam_tool(tensor)
            resized = np.array(ImageOps.contain(image, (img_size, img_size)))

            axes[row, col * 2].imshow(resized)
            axes[row, col * 2].set_title(f"原图 · 预测 {class_names[predicted]}", fontsize=8)
            axes[row, col * 2].axis("off")

            heat = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((resized.shape[1], resized.shape[0])))
            axes[row, col * 2 + 1].imshow(resized)
            axes[row, col * 2 + 1].imshow(heat, cmap="jet", alpha=0.45)
            axes[row, col * 2 + 1].set_title("Grad-CAM 关注区域", fontsize=8)
            axes[row, col * 2 + 1].axis("off")

    figure.suptitle("Grad-CAM 热力图（越红表示模型越关注）", fontsize=11)
    figure.tight_layout()
    out_path = out_dir / "gradcam_grid.png"
    figure.savefig(out_path)
    plt.close(figure)
    cam_tool.remove()
    print(f"Grad-CAM 已保存: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
