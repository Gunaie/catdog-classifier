"""步骤6前的评估：测试集指标 + 混淆矩阵 + ROC + 错例网格，产物写入 reports/。

用法：uv run python -m src.evaluate --ckpt models/best_resnet18.pth
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .checkpoint import build_from_bundle, read_bundle
from .config import DEFAULT_IMG_SIZE, REPORTS_DIR, SPLIT_FILE, ensure_dirs
from .dataset import build_loaders, load_split
from .engine import evaluate as run_eval


def _setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def plot_confusion(cm: np.ndarray, class_names: list[str], out_path: Path) -> Path:
    plt = _setup_matplotlib()
    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=150)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title("混淆矩阵")
    total = cm.sum()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = int(cm[i, j])
            ratio = value / total if total else 0
            ax.text(
                j,
                i,
                f"{value}\n{ratio*100:.1f}%",
                ha="center",
                va="center",
                color="white" if value > cm.max() * 0.6 else "black",
                fontsize=9,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_roc(y_true: np.ndarray, scores: np.ndarray, auc: float, out_path: Path) -> Path:
    plt = _setup_matplotlib()
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y_true, scores)
    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=150)
    ax.plot(fpr, tpr, label=f"ROC (AUC={auc:.4f})", color="#2b7cd3")
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax.set_xlabel("假正例率 FPR")
    ax.set_ylabel("真正例率 TPR")
    ax.set_title("ROC 曲线")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_errors(items: list[dict], class_names: list[str], out_path: Path, cols: int = 4) -> Path | None:
    if not items:
        return None
    plt = _setup_matplotlib()
    from PIL import Image, ImageOps

    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.9), dpi=150)
    axes = np.atleast_1d(axes).ravel()
    for ax, item in zip(axes, items):
        try:
            with Image.open(item["path"]) as im:
                img = ImageOps.contain(im.convert("RGB"), (256, 256))
        except Exception:  # noqa: BLE001
            img = None
        if img is not None:
            ax.imshow(img)
        ax.set_title(
            f"{class_names[item['label']]} → {class_names[item['pred']]}\n置信度 {item['prob']*100:.1f}%",
            fontsize=8,
            color="#c0392b",
        )
        ax.axis("off")
    for ax in axes[len(items) :]:
        ax.axis("off")
    fig.suptitle("高置信度错例（按置信度降序）", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="测试集评估与可视化")
    parser.add_argument("--ckpt", default="models/best_resnet18.pth")
    parser.add_argument("--split-file", default=str(SPLIT_FILE))
    parser.add_argument("--data-root", default="")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out-dir", default=str(REPORTS_DIR))
    parser.add_argument("--top-errors", type=int, default=16)
    args = parser.parse_args()

    ensure_dirs()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = read_bundle(args.ckpt)
    class_names = bundle.get("class_names", ["cat", "dog"])
    img_size = int(bundle.get("img_size", DEFAULT_IMG_SIZE))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_from_bundle(bundle).to(device).eval()

    payload = load_split(Path(args.split_file))
    if args.data_root:
        payload["meta"]["data_root"] = args.data_root
    data_root = Path(payload["meta"]["data_root"])

    _, _, test_loader = build_loaders(
        payload, img_size=img_size, batch_size=args.batch_size, num_workers=args.num_workers
    )
    import torch.nn as nn

    criterion = nn.CrossEntropyLoss()
    stats = run_eval(model, test_loader, criterion, device, return_probs=True)

    probs = stats["probs"].numpy()
    y_true = stats["labels"].numpy()
    y_pred = probs.argmax(axis=1)
    scores = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]

    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    metrics = {
        "model": bundle.get("model_name"),
        "img_size": img_size,
        "ckpt": str(args.ckpt),
        "num_test": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100, 4),
        "precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)) * 100, 4),
        "recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)) * 100, 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)) * 100, 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "report": classification_report(y_true, y_pred, target_names=class_names, zero_division=0),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    plot_confusion(cm, class_names, out_dir / "confusion_matrix.png")
    plot_roc(y_true, scores, metrics["roc_auc"], out_dir / "roc_curve.png")

    errors = []
    samples = [s for s in payload["samples"] if s["split"] == "test"]
    for idx in np.where(y_pred != y_true)[0]:
        path = data_root / samples[idx]["path"]
        errors.append(
            {
                "path": str(path),
                "label": int(y_true[idx]),
                "pred": int(y_pred[idx]),
                "prob": float(probs[idx, y_pred[idx]]),
            }
        )
    errors.sort(key=lambda e: e["prob"], reverse=True)
    plot_errors(errors[: args.top_errors], class_names, out_dir / "top_errors.png")

    print(f"测试集样本数: {metrics['num_test']}")
    print(
        f"准确率 {metrics['accuracy']:.2f}% | 精确率 {metrics['precision']:.2f}% | "
        f"召回率 {metrics['recall']:.2f}% | F1 {metrics['f1_macro']:.2f} | AUC {metrics['roc_auc']:.4f}"
    )
    print(metrics["report"])
    print(f"图表已写入 {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
