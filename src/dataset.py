"""数据层：预处理、分层划分（split.json）、Dataset 与 DataLoader。

用法：uv run python -m src.dataset --data-root dataset
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import (
    CLASS_NAMES,
    DEFAULT_IMG_SIZE,
    IMG_EXTS,
    MEAN,
    SPLIT_FILE,
    STD,
    ensure_dirs,
)
from .validate_data import file_md5


# ---------------------------------------------------------------- transforms
def build_transforms(img_size: int = DEFAULT_IMG_SIZE):
    """训练用增强变换 + 评估用确定性变换，彼此严格分离。"""
    normalize = transforms.Normalize(MEAN, STD)
    if hasattr(transforms, "TrivialAugmentWide"):
        augment = transforms.TrivialAugmentWide()
    else:  # 旧版 torchvision 回退
        augment = transforms.ColorJitter(0.3, 0.3, 0.3, 0.05)

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(),
            augment,
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(int(img_size * 256 / 224)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_tf, eval_tf


# -------------------------------------------------------------------- 扫描
def scan_samples(data_root: Path) -> list[dict]:
    """按 CLASS_NAMES 固定顺序扫描，避免依赖文件夹字母序造成标签翻转。"""
    if not data_root.is_dir():
        raise FileNotFoundError(f"数据根目录不存在: {data_root}")

    subdirs = sorted(p.name for p in data_root.iterdir() if p.is_dir())
    if subdirs != CLASS_NAMES:
        raise ValueError(f"数据根目录 {data_root} 下子目录必须恰为 {CLASS_NAMES}，实际为 {subdirs}")

    samples: list[dict] = []
    for label, cls in enumerate(CLASS_NAMES):
        for path in sorted((data_root / cls).iterdir()):
            if path.is_file() and path.suffix.lower() in IMG_EXTS:
                samples.append({"path": f"{cls}/{path.name}", "label": label})
    if not samples:
        raise ValueError(f"{data_root} 下没有找到任何图片（支持 {sorted(IMG_EXTS)}）")
    return samples


# -------------------------------------------------------------------- 划分
def create_split(
    data_root: Path,
    split_file: Path = SPLIT_FILE,
    seed: int = 42,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    dedupe: bool = True,
) -> dict:
    """分层 8:1:1 划分并固化，重复图默认只保留首次出现的那张。"""
    samples = scan_samples(data_root)

    removed_dupes: list[str] = []
    if dedupe:
        seen: dict[str, str] = {}
        kept: list[dict] = []
        for item in samples:
            digest = file_md5(data_root / item["path"])
            if digest in seen:
                removed_dupes.append(item["path"])
                continue
            seen[digest] = item["path"]
            kept.append(item)
        samples = kept

    rng = random.Random(seed)
    by_split: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for label in range(len(CLASS_NAMES)):
        items = [s for s in samples if s["label"] == label]
        rng.shuffle(items)
        n = len(items)
        n_val = max(1, int(round(n * val_ratio)))
        n_test = max(1, int(round(n * test_ratio)))
        by_split["val"].extend(items[:n_val])
        by_split["test"].extend(items[n_val : n_val + n_test])
        by_split["train"].extend(items[n_val + n_test :])

    records = []
    for split_name, items in by_split.items():
        for item in items:
            records.append({**item, "split": split_name})
    rng.shuffle(records)

    payload = {
        "meta": {
            "data_root": str(data_root),
            "seed": seed,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "class_names": CLASS_NAMES,
            "counts": {k: len(v) for k, v in by_split.items()},
            "per_class": {
                cls: {k: sum(1 for s in v if s["label"] == i) for k, v in by_split.items()}
                for i, cls in enumerate(CLASS_NAMES)
            },
            "dedupe_removed": len(removed_dupes),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        },
        "samples": records,
    }

    split_file.parent.mkdir(parents=True, exist_ok=True)
    split_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"划分完成 -> {split_file}")
    print(f"  训练 {payload['meta']['counts']['train']} / 验证 {payload['meta']['counts']['val']} / 测试 {payload['meta']['counts']['test']}")
    if removed_dupes:
        print(f"  去重移除 {len(removed_dupes)} 张重复图")
    return payload


def load_split(split_file: Path = SPLIT_FILE) -> dict:
    if not split_file.is_file():
        raise FileNotFoundError(f"划分文件不存在: {split_file}，请先运行 uv run python -m src.dataset")
    return json.loads(split_file.read_text(encoding="utf-8"))


def ensure_split(
    data_root: Path, split_file: Path = SPLIT_FILE, seed: int = 42, force: bool = False
) -> dict:
    """已有划分且数据根一致时直接复用，保证训练/评估/界面同源。"""
    if split_file.is_file() and not force:
        payload = load_split(split_file)
        if Path(payload["meta"]["data_root"]).resolve() == data_root.resolve():
            return payload
        print("检测到 split.json 的数据根与当前不一致，重新划分")
    return create_split(data_root, split_file, seed)


# ------------------------------------------------------------------ Dataset
class CatDogDataset(Dataset):
    def __init__(self, data_root: Path, samples: list[dict], transform=None):
        self.data_root = Path(data_root)
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        item = self.samples[index]
        path = self.data_root / item["path"]
        try:
            from PIL import Image

            with Image.open(path) as im:
                image = im.convert("RGB")
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"读取图片失败: {path} ({type(exc).__name__}: {exc})") from exc

        if self.transform is not None:
            image = self.transform(image)
        return image, item["label"]


def _subset(dataset: Dataset, fraction: float, seed: int) -> Dataset:
    if fraction >= 1.0:
        return dataset
    rng = random.Random(seed)
    count = max(2, int(len(dataset) * fraction))
    indices = sorted(rng.sample(range(len(dataset)), count))
    return torch.utils.data.Subset(dataset, indices)


def build_datasets(
    split_payload: dict, img_size: int = DEFAULT_IMG_SIZE, subset: float = 1.0, seed: int = 42
):
    data_root = Path(split_payload["meta"]["data_root"])
    train_tf, eval_tf = build_transforms(img_size)
    groups: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for item in split_payload["samples"]:
        groups[item["split"]].append(item)

    train_ds = _subset(CatDogDataset(data_root, groups["train"], train_tf), subset, seed)
    val_ds = CatDogDataset(data_root, groups["val"], eval_tf)
    test_ds = CatDogDataset(data_root, groups["test"], eval_tf)
    return train_ds, val_ds, test_ds


_WORKER_SEED = 42


def _worker_init(worker_id: int) -> None:
    """模块级函数（Windows spawn 要求可 pickle，不能用闭包）。"""
    import numpy as np

    seed = _WORKER_SEED + worker_id
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)


def build_loaders(
    split_payload: dict,
    img_size: int = DEFAULT_IMG_SIZE,
    batch_size: int = 64,
    num_workers: int = 4,
    subset: float = 1.0,
    seed: int = 42,
):
    global _WORKER_SEED
    _WORKER_SEED = seed
    train_ds, val_ds, test_ds = build_datasets(split_payload, img_size, subset, seed)

    common = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available(), worker_init_fn=_worker_init)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True, persistent_workers=num_workers > 0, **common
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, persistent_workers=num_workers > 0, **common)
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, persistent_workers=num_workers > 0, **common
    )
    return train_loader, val_loader, test_loader


def main() -> None:
    parser = argparse.ArgumentParser(description="生成数据划分并自检")
    parser.add_argument("--data-root", default="dataset")
    parser.add_argument("--split-file", default=str(SPLIT_FILE))
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    parser.add_argument("--force", action="store_true", help="强制重新划分")
    args = parser.parse_args()

    ensure_dirs()
    payload = ensure_split(Path(args.data_root), Path(args.split_file), force=args.force)
    train_loader, val_loader, test_loader = build_loaders(payload, img_size=args.img_size, batch_size=8, num_workers=0)
    images, labels = next(iter(train_loader))
    print(f"一个 batch: images={tuple(images.shape)} labels={labels.tolist()}")
    print(f"批次数量: train={len(train_loader)} val={len(val_loader)} test={len(test_loader)}")
    print(f"像素范围: [{images.min():.2f}, {images.max():.2f}]（归一化后应含负值）")


if __name__ == "__main__":
    main()
