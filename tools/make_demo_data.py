"""生成合成 demo 数据集（非真实数据），仅用于在真实数据集到位前跑通全链路。

用法：uv run python tools/make_demo_data.py --out dataset_demo --per-class 80
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


def _background(draw: ImageDraw.ImageDraw, size: int, rng: random.Random) -> None:
    base = rng.randint(200, 245)
    draw.rectangle([0, 0, size, size], fill=(base, base - rng.randint(0, 15), base - rng.randint(0, 25)))
    for _ in range(rng.randint(4, 9)):
        x0, y0 = rng.randint(0, size - 20), rng.randint(0, size - 20)
        w, h = rng.randint(8, 40), rng.randint(8, 40)
        shade = rng.randint(150, 235)
        draw.rectangle([x0, y0, x0 + w, y0 + h], fill=(shade, shade, shade))


def draw_cat(draw: ImageDraw.ImageDraw, size: int, rng: random.Random) -> None:
    cx, cy = size // 2 + rng.randint(-12, 12), size // 2 + rng.randint(-8, 8)
    r = rng.randint(38, 52)
    color = (rng.randint(200, 250), rng.randint(120, 175), rng.randint(40, 90))
    # 尖耳：两个三角形
    ear = r // 2
    draw.polygon([(cx - r + 6, cy - r + 10), (cx - r + 2, cy - r - ear), (cx - r + ear + 6, cy - r + 6)], fill=color)
    draw.polygon([(cx + r - 6, cy - r + 10), (cx + r - 2, cy - r - ear), (cx + r - ear - 6, cy - r + 6)], fill=color)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
    # 眼睛 + 胡须
    eye = max(3, r // 8)
    draw.ellipse([cx - r // 2 - eye, cy - eye, cx - r // 2 + eye, cy + eye], fill=(20, 20, 20))
    draw.ellipse([cx + r // 2 - eye, cy - eye, cx + r // 2 + eye, cy + eye], fill=(20, 20, 20))
    for offset in (-8, 0, 8):
        draw.line([cx - 6, cy + r // 3 + offset // 3, cx - r - 16, cy + r // 3 + offset], fill=(60, 60, 60), width=1)
        draw.line([cx + 6, cy + r // 3 + offset // 3, cx + r + 16, cy + r // 3 + offset], fill=(60, 60, 60), width=1)


def draw_dog(draw: ImageDraw.ImageDraw, size: int, rng: random.Random) -> None:
    cx, cy = size // 2 + rng.randint(-12, 12), size // 2 + rng.randint(-8, 8)
    r = rng.randint(38, 52)
    color = (rng.randint(140, 190), rng.randint(90, 130), rng.randint(50, 90))
    # 垂耳：两侧长椭圆
    draw.ellipse([cx - r - r // 3, cy - r // 2, cx - r + r // 2, cy + r], fill=(color[0] - 25, color[1] - 20, color[2] - 15))
    draw.ellipse([cx + r - r // 2, cy - r // 2, cx + r + r // 3, cy + r], fill=(color[0] - 25, color[1] - 20, color[2] - 15))
    draw.ellipse([cx - r, cy - r + r // 4, cx + r, cy + r], fill=color)
    # 口鼻 + 眼睛
    draw.ellipse([cx - r // 2, cy + r // 3, cx + r // 2, cy + r], fill=(color[0] + 15, color[1] + 15, color[2] + 20))
    draw.ellipse([cx - 4, cy + r // 2, cx + 4, cy + r // 2 + 8], fill=(25, 25, 25))
    eye = max(3, r // 8)
    draw.ellipse([cx - r // 2 - eye, cy - eye, cx + r // 2 - eye, cy + eye], fill=(25, 25, 25))
    draw.ellipse([cx + r // 2 - eye, cy - eye, cx + r // 2 + eye, cy + eye], fill=(25, 25, 25))


def generate(out: Path, per_class: int, size: int, seed: int) -> None:
    rng = random.Random(seed)
    for label, painter in (("cat", draw_cat), ("dog", draw_dog)):
        folder = out / label
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(per_class):
            canvas = Image.new("RGB", (size, size))
            draw = ImageDraw.Draw(canvas)
            _background(draw, size, rng)
            painter(draw, size, rng)
            canvas = canvas.rotate(rng.uniform(-8, 8), resample=Image.BICUBIC)
            canvas = ImageEnhance.Brightness(canvas).enhance(rng.uniform(0.9, 1.1))
            if rng.random() < 0.3:
                canvas = canvas.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))
            canvas.save(folder / f"{label}_{index:04d}.png")
    print(f"合成 demo 数据集已生成：{out}（每类 {per_class} 张，{size}×{size}）")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成合成 demo 数据集")
    parser.add_argument("--out", default="dataset_demo")
    parser.add_argument("--per-class", type=int, default=80)
    parser.add_argument("--size", type=int, default=160)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    generate(Path(args.out), args.per_class, args.size, args.seed)
