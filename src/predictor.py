"""推理核心：加载 bundle、单图/批量预测、可选 TTA。GUI 与 CLI 共用。"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps

from .checkpoint import load_model
from .config import IMG_EXTS
from .dataset import build_transforms

Image.MAX_IMAGE_PIXELS = 200_000_000  # 手动放开超大图限制，读取后再缩放


def pick_device(preferred: str | None = None) -> torch.device:
    if preferred:
        device = torch.device(preferred)
        if device.type == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CatDogPredictor:
    def __init__(self, ckpt_path: str | Path | None = None, device: str | None = None):
        self.device = pick_device(device)
        self.model = None
        self.bundle: dict = {}
        self.class_names: list[str] = []
        self.img_size: int = 224
        self.transform = None
        self.ckpt_path: Path | None = None
        if ckpt_path is not None:
            self.load(ckpt_path)

    # ------------------------------------------------------------------ 加载
    def load(self, ckpt_path: str | Path) -> "CatDogPredictor":
        ckpt_path = Path(ckpt_path)
        model, bundle = load_model(ckpt_path, self.device)
        if not hasattr(model, "fc"):
            raise ValueError(f"{ckpt_path} 不是受支持的模型文件")

        self.model = model
        self.bundle = bundle
        self.ckpt_path = ckpt_path
        self.class_names = bundle.get("class_names", ["cat", "dog"])
        self.img_size = int(bundle.get("img_size", 224))
        _, self.transform = build_transforms(self.img_size)
        return self

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    @property
    def summary(self) -> str:
        if not self.is_ready:
            return "未加载模型"
        metrics = self.bundle.get("metrics", {})
        val_acc = metrics.get("val_acc")
        acc_text = f" · 验证集 {val_acc:.2f}%" if isinstance(val_acc, (int, float)) else ""
        return f"{self.bundle.get('model_name', '?')} · {self.img_size}px{acc_text}"

    # ------------------------------------------------------------------ 推理
    def _tensor(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def _forward(self, image: Image.Image, tta: bool) -> torch.Tensor:
        logits = self.model(self._tensor(image))
        if tta:
            logits = logits + self.model(self._tensor(ImageOps.mirror(image)))
            logits = logits / 2
        return torch.softmax(logits.float(), dim=1)[0].cpu()

    def predict(self, image_path: str | Path, tta: bool = False) -> dict:
        if not self.is_ready:
            return {"ok": False, "error": "模型未加载", "path": str(image_path)}

        path = Path(image_path)
        started = time.perf_counter()
        try:
            with Image.open(path) as im:
                image = im.convert("RGB")
        except Exception as exc:  # noqa: BLE001 - 损坏/非图片统一兜底
            return {"ok": False, "error": f"无法读取图片: {type(exc).__name__}: {exc}", "path": str(path)}

        probs = self._forward(image, tta)
        index = int(probs.argmax().item())
        return {
            "ok": True,
            "path": str(path),
            "label": self.class_names[index],
            "prob": float(probs[index].item()),
            "probs": {name: float(probs[i].item()) for i, name in enumerate(self.class_names)},
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            "size": image.size,
            "tta": tta,
        }

    def predict_batch(self, paths: list[str | Path], tta: bool = False, progress=None) -> list[dict]:
        results = []
        for i, path in enumerate(paths, start=1):
            results.append(self.predict(path, tta=tta))
            if progress is not None:
                progress(i, len(paths), results[-1])
        return results

    def predict_dir(self, folder: str | Path, tta: bool = False, progress=None) -> list[dict]:
        folder = Path(folder)
        paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
        return self.predict_batch(paths, tta=tta, progress=progress)


def export_csv(results: list[dict], out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "label", "confidence", "cat_prob", "dog_prob", "elapsed_ms", "error"])
        for item in results:
            probs = item.get("probs", {})
            writer.writerow(
                [
                    Path(item.get("path", "")).name,
                    item.get("label", ""),
                    f"{item.get('prob', 0):.4f}" if item.get("ok") else "",
                    f"{probs.get('cat', 0):.4f}",
                    f"{probs.get('dog', 0):.4f}",
                    item.get("elapsed_ms", ""),
                    item.get("error", ""),
                ]
            )
    return out_path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="命令行单图/批量预测")
    parser.add_argument("--ckpt", default="models/best_resnet18.pth")
    parser.add_argument("--image", default="")
    parser.add_argument("--dir", default="")
    parser.add_argument("--export", default="")
    parser.add_argument("--tta", action="store_true")
    args = parser.parse_args()

    predictor = CatDogPredictor(args.ckpt)
    print(f"模型: {predictor.summary} | 设备: {predictor.device}")
    if args.image:
        print(predictor.predict(args.image, tta=args.tta))
    if args.dir:
        results = predictor.predict_dir(args.dir, tta=args.tta)
        for item in results:
            if item["ok"]:
                print(f"{Path(item['path']).name}: {item['label']} ({item['prob']*100:.1f}%)")
            else:
                print(f"{Path(item['path']).name}: 失败 {item['error']}")
        if args.export:
            print(f"已导出 {export_csv(results, args.export)}")


if __name__ == "__main__":
    main()
