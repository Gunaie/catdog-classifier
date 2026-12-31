"""步骤3-5：训练入口（两阶段迁移学习 / AMP / 余弦退火 / 早停 / bundle 存档）。

用法：
  uv run python -m src.train --data-root dataset --model resnet18 --epochs 15
  uv run python -m src.train --data-root dataset_demo --split-file data/split_demo.json --epochs 2
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .checkpoint import save_bundle
from .config import (
    CLASS_NAMES,
    DATA_DIR,
    LOGS_DIR,
    MODELS_DIR,
    SPLIT_FILE,
    SUPPORTED_MODELS,
    TrainConfig,
    ensure_dirs,
)
from .dataset import build_loaders, ensure_split
from .engine import evaluate, train_one_epoch
from .models import build_model, count_params, set_backbone_trainable


def parse_args() -> argparse.Namespace:
    d = TrainConfig()
    parser = argparse.ArgumentParser(description="猫狗分类训练（工程化版）")
    parser.add_argument("--model", default=d.model, choices=SUPPORTED_MODELS)
    parser.add_argument("--data-root", default=str(DATA_DIR))
    parser.add_argument("--split-file", default=str(SPLIT_FILE))
    parser.add_argument("--out-dir", default=str(MODELS_DIR))
    parser.add_argument("--epochs", type=int, default=d.epochs)
    parser.add_argument("--freeze-epochs", type=int, default=d.freeze_epochs)
    parser.add_argument("--batch-size", type=int, default=d.batch_size)
    parser.add_argument("--img-size", type=int, default=d.img_size)
    parser.add_argument("--lr", type=float, default=d.lr, help="微调阶段学习率")
    parser.add_argument("--lr-head", type=float, default=d.lr_head, help="冻结阶段（只训分类头）学习率")
    parser.add_argument("--weight-decay", type=float, default=d.weight_decay)
    parser.add_argument("--label-smoothing", type=float, default=d.label_smoothing)
    parser.add_argument("--patience", type=int, default=d.patience)
    parser.add_argument("--subset", type=float, default=d.subset, help="调试用：只用部分训练集")
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--num-workers", type=int, default=d.num_workers)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=d.amp)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True, help="是否加载 ImageNet 预训练权重")
    parser.add_argument("--device", default=d.device)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--force-split", action="store_true", help="强制重新划分数据集")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("[警告] 指定了 cuda 但当前环境不可用，回退到 cpu")
        return torch.device("cpu")
    return device


def setup_logger(name: str, log_file: Path) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(fmt)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def main() -> int:
    args = parse_args()
    ensure_dirs()
    seed_everything(args.seed)

    device = pick_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    data_root = Path(args.data_root)
    split_file = Path(args.split_file)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = setup_logger(f"train-{stamp}", LOGS_DIR / f"train_{args.model}_{stamp}.log")
    metrics_csv = LOGS_DIR / f"metrics_{args.model}_{stamp}.csv"

    logger.info("=" * 72)
    logger.info("猫狗分类训练开始")
    logger.info(f"设备: {device} | AMP: {amp_enabled} | torch: {torch.__version__}")
    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    payload = ensure_split(data_root, split_file, seed=args.seed, force=args.force_split)
    meta = payload["meta"]
    logger.info(
        f"数据划分: train={meta['counts']['train']} val={meta['counts']['val']} test={meta['counts']['test']}"
        f"（去重移除了 {meta['dedupe_removed']} 张）"
    )

    train_loader, val_loader, test_loader = build_loaders(
        payload,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        subset=args.subset,
        seed=args.seed,
    )
    logger.info(
        f"批次: train={len(train_loader)} val={len(val_loader)} test={len(test_loader)} | "
        f"训练样本 {len(train_loader.dataset)}"
    )

    model = build_model(
        args.model,
        num_classes=len(CLASS_NAMES),
        pretrained=args.pretrained and args.model != "simplecnn",
        freeze_backbone=args.freeze_epochs > 0 and args.model != "simplecnn",
        img_size=args.img_size,
    ).to(device)
    logger.info(f"模型: {args.model} | 参数量 {count_params(model)/1e6:.2f}M | 可训练 {count_params(model, True)/1e6:.2f}M")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    # ---- 阶段划分：先只训 head，再全量微调 ----
    freeze_epochs = args.freeze_epochs if args.model != "simplecnn" else 0
    freeze_epochs = min(freeze_epochs, max(0, args.epochs - 1))
    phases: list[dict] = []
    if freeze_epochs > 0:
        phases.append({"name": "head-only", "epochs": freeze_epochs, "lr": args.lr_head, "frozen": True})
    phases.append({"name": "finetune", "epochs": args.epochs - freeze_epochs, "lr": args.lr, "frozen": False})

    optimizer = None
    scheduler = None
    history: list[dict] = []
    best_acc = 0.0
    best_epoch = 0
    epochs_without_gain = 0
    global_epoch = 0
    start = time.time()

    with metrics_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["epoch", "phase", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "seconds"])

        for phase in phases:
            set_backbone_trainable(model, not phase["frozen"])
            optimizer = build_optimizer(model, phase["lr"], args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, phase["epochs"]), eta_min=1e-6)
            logger.info(
                f"阶段 {phase['name']}: {phase['epochs']} epoch, lr={phase['lr']}, "
                f"可训练参数 {count_params(model, True)/1e6:.2f}M"
            )

            for _ in range(phase["epochs"]):
                global_epoch += 1
                epoch_start = time.time()
                train_stats = train_one_epoch(
                    model,
                    train_loader,
                    criterion,
                    optimizer,
                    scaler,
                    device,
                    amp_enabled,
                    global_epoch,
                    args.epochs,
                    log_every=args.log_every,
                    frozen_bn_eval=phase["frozen"],
                )
                val_stats = evaluate(model, val_loader, criterion, device)
                lr_now = optimizer.param_groups[0]["lr"]
                scheduler.step()

                elapsed = time.time() - epoch_start
                logger.info(
                    f"Epoch [{global_epoch}/{args.epochs}] ({phase['name']}) "
                    f"Train Loss: {train_stats['loss']:.4f} Acc: {train_stats['acc']:.2f}% | "
                    f"Val Loss: {val_stats['loss']:.4f} Acc: {val_stats['acc']:.2f}% | "
                    f"lr={lr_now:.2e} | {elapsed:.1f}s"
                )
                writer.writerow(
                    [
                        global_epoch,
                        phase["name"],
                        f"{lr_now:.6e}",
                        f"{train_stats['loss']:.4f}",
                        f"{train_stats['acc']:.2f}",
                        f"{val_stats['loss']:.4f}",
                        f"{val_stats['acc']:.2f}",
                        f"{elapsed:.1f}",
                    ]
                )
                fh.flush()
                history.append(
                    {
                        "epoch": global_epoch,
                        "phase": phase["name"],
                        "train_loss": train_stats["loss"],
                        "train_acc": train_stats["acc"],
                        "val_loss": val_stats["loss"],
                        "val_acc": val_stats["acc"],
                    }
                )

                config_dict = {
                    **vars(args),
                    "amp_enabled": amp_enabled,
                    "device": str(device),
                    "freeze_epochs": freeze_epochs,
                }
                metrics = {
                    "val_acc": round(val_stats["acc"], 4),
                    "val_loss": round(val_stats["loss"], 4),
                    "train_acc": round(train_stats["acc"], 4),
                    "best_epoch": global_epoch,
                    "history": history,
                }
                save_bundle(
                    out_dir / f"last_{args.model}.pth",
                    model,
                    args.model,
                    args.img_size,
                    CLASS_NAMES,
                    metrics,
                    config_dict,
                )

                if val_stats["acc"] > best_acc:
                    best_acc = val_stats["acc"]
                    best_epoch = global_epoch
                    epochs_without_gain = 0
                    save_bundle(
                        out_dir / f"best_{args.model}.pth",
                        model,
                        args.model,
                        args.img_size,
                        CLASS_NAMES,
                        metrics,
                        config_dict,
                    )
                    logger.info(f"  ↑ 新的最优验证准确率 {best_acc:.2f}%，已保存 best_{args.model}.pth")
                else:
                    epochs_without_gain += 1
                    if epochs_without_gain >= args.patience:
                        logger.info(f"  验证准确率连续 {args.patience} 个 epoch 未提升，提前停止")
                        break
            if epochs_without_gain >= args.patience:
                break

    # ---- 用最优权重在测试集上做最终评估，并回写 bundle ----
    logger.info("训练循环结束，加载最优权重评估测试集")
    from .checkpoint import load_model

    best_path = out_dir / f"best_{args.model}.pth"
    model_best, bundle = load_model(best_path, device)
    test_stats = evaluate(model_best, test_loader, criterion, device)
    bundle["metrics"].update(
        {
            "val_acc": round(best_acc, 4),
            "test_acc": round(test_stats["acc"], 4),
            "test_loss": round(test_stats["loss"], 4),
            "best_epoch": best_epoch,
            "history": history,
        }
    )
    torch.save(bundle, best_path)

    total_seconds = time.time() - start
    logger.info("=" * 72)
    logger.info(f"最优验证准确率: {best_acc:.2f}% (epoch {best_epoch})")
    logger.info(f"测试集准确率: {test_stats['acc']:.2f}%")
    logger.info(f"模型已保存: {best_path}")
    logger.info(f"指标明细: {metrics_csv}")
    logger.info(f"总耗时: {total_seconds/60:.1f} 分钟")

    print("\n训练完成")
    print(f"  最优验证准确率 {best_acc:.2f}%（epoch {best_epoch}）")
    print(f"  测试集准确率 {test_stats['acc']:.2f}%")
    print(f"  模型文件 {best_path}")
    (LOGS_DIR / f"last_run_{args.model}.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "best_val_acc": best_acc,
                "best_epoch": best_epoch,
                "test_acc": test_stats["acc"],
                "history": history,
                "config": vars(args),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
