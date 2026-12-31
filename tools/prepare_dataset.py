"""把 Kaggle Dogs vs Cats 原始数据整理成 dataset/cat、dataset/dog。

用法：
  uv run python tools/prepare_dataset.py --zip "%TEMP%\\kagglecatsanddogs_5340.zip"
  uv run python tools/prepare_dataset.py --images-dir D:\\PetImages --format jpg

处理内容：过滤损坏图片、跨类别 md5 去重、按需缩放并转成 PNG，默认取 4005 张猫 / 4023 张狗。
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import zipfile
from pathlib import Path

from PIL import Image
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _numeric_key(path: Path):
    stem = path.stem
    return (0, int(stem)) if stem.isdigit() else (1, stem)


def _extract_zip(zip_path: Path, workdir: Path) -> Path:
    """只解出 PetImages 下的图片，返回 PetImages 目录。"""
    with zipfile.ZipFile(zip_path) as archive:
        members = [m for m in archive.namelist() if "PetImages" in m and Path(m).suffix.lower() in IMG_EXTS]
        print(f"压缩包内图片 {len(members)} 张，开始解压…")
        for member in tqdm(members, desc="解压", unit="file"):
            archive.extract(member, workdir)

    for candidate in workdir.rglob("PetImages"):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("压缩包内未找到 PetImages 目录")


def _process_class(
    src_dir: Path,
    dst_dir: Path,
    limit: int,
    seen: set[str],
    max_side: int,
    fmt: str,
) -> dict:
    dst_dir.mkdir(parents=True, exist_ok=True)
    files = sorted((p for p in src_dir.iterdir() if p.suffix.lower() in IMG_EXTS), key=_numeric_key)

    stats = {"kept": 0, "corrupt": 0, "duplicate": 0, "scanned": 0}
    for path in tqdm(files, desc=f"整理 {src_dir.name}", unit="img"):
        if stats["kept"] >= limit:
            break
        stats["scanned"] += 1

        try:
            with Image.open(path) as probe:
                probe.verify()
            with Image.open(path) as image:
                image = image.convert("RGB")
        except Exception:  # noqa: BLE001 - 数据集自带若干损坏/非图片文件
            stats["corrupt"] += 1
            continue

        digest = hashlib.md5(path.read_bytes()).hexdigest()
        if digest in seen:
            stats["duplicate"] += 1
            continue
        seen.add(digest)

        if max_side and max(image.size) > max_side:
            image.thumbnail((max_side, max_side), Image.LANCZOS)

        index = stats["kept"]
        out_path = dst_dir / f"{src_dir.name.lower()}_{index:04d}.{fmt}"
        if fmt == "png":
            image.save(out_path, format="PNG")
        elif fmt == "jpg":
            image.save(out_path, format="JPEG", quality=95)
        else:
            raise ValueError(f"不支持的输出格式: {fmt}")
        stats["kept"] += 1

    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="整理猫狗数据集")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--zip", default="", help="Kaggle Dogs vs Cats 压缩包路径")
    source.add_argument("--images-dir", default="", help="已解压的 PetImages 目录")
    parser.add_argument("--out", default="dataset", help="输出根目录（内含 cat/ dog/）")
    parser.add_argument("--cat-count", type=int, default=4005)
    parser.add_argument("--dog-count", type=int, default=4023)
    parser.add_argument("--max-side", type=int, default=512, help="最长边上限，0 表示不缩放")
    parser.add_argument("--format", default="png", choices=["png", "jpg"])
    args = parser.parse_args()

    if args.zip:
        images_dir = _extract_zip(Path(args.zip), Path(tempfile.mkdtemp(prefix="catdog_")))
    else:
        images_dir = Path(args.images_dir)

    if not images_dir.is_dir():
        raise SystemExit(f"目录不存在: {images_dir}")

    out_root = Path(args.out)
    seen: set[str] = set()
    summary = {}
    for cls, limit in (("Cat", args.cat_count), ("Dog", args.dog_count)):
        src_dir = images_dir / cls
        if not src_dir.is_dir():
            raise SystemExit(f"缺少子目录: {src_dir}")
        summary[cls] = _process_class(src_dir, out_root / cls.lower(), limit, seen, args.max_side, args.format)

    print("\n整理完成")
    for cls, stats in summary.items():
        print(
            f"  {cls}: 扫描 {stats['scanned']}，保留 {stats['kept']}，"
            f"损坏 {stats['corrupt']}，重复 {stats['duplicate']} -> {out_root / cls.lower()}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
