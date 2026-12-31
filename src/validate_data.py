"""数据集体检：数量、格式、损坏文件、尺寸分布、重复图，结果写入 reports/data_report.json。

用法：uv run python -m src.validate_data [--data-root dataset]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from .config import CLASS_NAMES, DATA_DIR, IMG_EXTS, REPORTS_DIR, ensure_dirs


def file_md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        h.update(f.read(chunk))
    h.update(str(path.stat().st_size).encode())
    return h.hexdigest()


def inspect_image(path: Path) -> tuple[tuple[int, int] | None, str | None]:
    """返回 (尺寸, 错误信息)。用 verify() 校验完整性，再重新打开读尺寸。"""
    from PIL import Image

    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            return im.size, None
    except Exception as exc:  # noqa: BLE001 - 损坏原因种类繁多，统一记录
        return None, f"{type(exc).__name__}: {exc}"


def validate(data_root: Path, verbose: bool = True) -> dict:
    report: dict = {
        "data_root": str(data_root),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "classes": {},
        "errors": [],
        "warnings": [],
        "duplicates": [],
        "ok": True,
    }

    if not data_root.is_dir():
        report["ok"] = False
        report["errors"].append(f"数据根目录不存在: {data_root}")
        return report

    subdirs = sorted(p.name for p in data_root.iterdir() if p.is_dir())
    if subdirs != CLASS_NAMES:
        report["ok"] = False
        report["errors"].append(f"子目录必须恰为 {CLASS_NAMES}，实际为 {subdirs}")

    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover
        tqdm = None

    md5_groups: dict[str, list[str]] = {}
    sizes: list[tuple[int, int]] = []

    for cls in CLASS_NAMES:
        cls_dir = data_root / cls
        cls_info = {"count": 0, "ext": Counter(), "corrupt": [], "too_small": []}
        if not cls_dir.is_dir():
            report["errors"].append(f"缺少类别目录: {cls_dir}")
            report["classes"][cls] = cls_info
            continue

        files = sorted(p for p in cls_dir.iterdir() if p.is_file())
        iterator = tqdm(files, desc=f"体检 {cls}", unit="img") if tqdm else files
        for path in iterator:
            if path.suffix.lower() not in IMG_EXTS:
                cls_info["ext"][path.suffix.lower() or "<none>"] += 1
                report["warnings"].append(f"跳过非图片文件: {path.name}")
                continue

            size, err = inspect_image(path)
            if err:
                cls_info["corrupt"].append({"file": path.name, "error": err})
                continue

            cls_info["count"] += 1
            cls_info["ext"][path.suffix.lower()] += 1
            sizes.append(size)
            if min(size) < 64:
                cls_info["too_small"].append({"file": path.name, "size": list(size)})

            md5_groups.setdefault(file_md5(path), []).append(f"{cls}/{path.name}")

        report["classes"][cls] = cls_info

    dup_groups = [g for g in md5_groups.values() if len(g) > 1]
    report["duplicates"] = dup_groups

    if sizes:
        import statistics

        widths = [w for w, _ in sizes]
        heights = [h for _, h in sizes]
        report["size_stats"] = {
            "count": len(sizes),
            "width_min": min(widths),
            "width_median": statistics.median(widths),
            "width_max": max(widths),
            "height_min": min(heights),
            "height_median": statistics.median(heights),
            "height_max": max(heights),
            "area_median": statistics.median([w * h for w, h in sizes]),
        }

    counts = {c: report["classes"].get(c, {}).get("count", 0) for c in CLASS_NAMES}
    if counts["cat"] and counts["dog"]:
        ratio = max(counts.values()) / min(counts.values())
        report["balance_ratio"] = round(ratio, 4)
        if ratio > 1.3:
            report["warnings"].append(f"类别不均衡（比值 {ratio:.2f}），建议重采样或加权损失")

    total_corrupt = sum(len(report["classes"].get(c, {}).get("corrupt", [])) for c in CLASS_NAMES)
    if total_corrupt:
        report["ok"] = False
        report["errors"].append(f"发现 {total_corrupt} 张损坏图片，需先清理")

    report["counts"] = counts
    report["total"] = sum(counts.values())
    report["duplicate_groups"] = len(dup_groups)

    if verbose:
        print(f"\n数据根目录: {data_root}")
        for cls in CLASS_NAMES:
            info = report["classes"].get(cls, {})
            print(
                f"  {cls}: {info.get('count', 0)} 张, 格式 {dict(info.get('ext', {}))}, "
                f"损坏 {len(info.get('corrupt', []))}, 过小(<64px) {len(info.get('too_small', []))}"
            )
        if "size_stats" in report:
            s = report["size_stats"]
            print(
                f"  尺寸: 宽 {s['width_min']}~{s['width_max']} (中位 {s['width_median']}), "
                f"高 {s['height_min']}~{s['height_max']} (中位 {s['height_median']})"
            )
        print(f"  重复组: {report['duplicate_groups']}")
        for err in report["errors"]:
            print(f"  [错误] {err}")
        for warn in report["warnings"][:10]:
            print(f"  [提示] {warn}")
        print(f"结论: {'通过' if report['ok'] else '不通过'}")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="数据集体检")
    parser.add_argument("--data-root", default=str(DATA_DIR))
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    ensure_dirs()
    report = validate(Path(args.data_root))
    out = Path(args.out) if args.out else REPORTS_DIR / "data_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已写入: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
