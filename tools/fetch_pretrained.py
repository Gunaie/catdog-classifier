"""下载 ImageNet 预训练权重（download.pytorch.org 不可达时使用 ModelScope 镜像）。

用法：
  uv run python tools/fetch_pretrained.py --arch resnet18
  uv run python tools/fetch_pretrained.py --arch resnet34

下载后保存为 weights/<arch>_imagenet.pth，src/models.py 会自动优先使用它。
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

MIRRORS = {
    "resnet18": "https://modelscope.cn/api/v1/models/timm/resnet18.a1_in1k/repo?Revision=master&FilePath=pytorch_model.bin",
    "resnet34": "https://modelscope.cn/api/v1/models/timm/resnet34.a1_in1k/repo?Revision=master&FilePath=pytorch_model.bin",
}


def download(url: str, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size > 40 * 1024 * 1024:
        print(f"已存在，跳过下载：{target}")
        return target

    print(f"下载中：{url}")
    with urllib.request.urlopen(url, timeout=60) as response, target.open("wb") as fh:
        total = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            downloaded += len(chunk)
            if total:
                print(f"\r  {downloaded/1024/1024:.1f}/{total/1024/1024:.1f} MB", end="")
    print(f"\n已保存：{target}（{target.stat().st_size/1024/1024:.1f} MB）")
    return target


def verify(arch: str, path: Path) -> None:
    import torch
    from torchvision import models as tvm

    state = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    state = {k.replace("module.", ""): v for k, v in state.items()}

    model = getattr(tvm, arch)(weights=None)
    own = model.state_dict()
    matched = [k for k in own if k in state and state[k].shape == own[k].shape]
    missing = [k for k in own if k not in matched]
    print(f"键匹配：{len(matched)}/{len(own)}，缺失 {len(missing)} 个")
    if missing[:5]:
        print(f"  缺失示例：{missing[:5]}")
    if len(matched) < len(own) * 0.9:
        raise SystemExit("匹配率过低，权重与模型结构不兼容，请换一个镜像")
    print("权重文件与 torchvision 结构兼容，可直接用于迁移学习")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="下载 ImageNet 预训练权重（ModelScope 镜像）")
    parser.add_argument("--arch", default="resnet18", choices=sorted(MIRRORS))
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    target = Path(args.out) if args.out else Path("weights") / f"{args.arch}_imagenet.pth"
    download(MIRRORS[args.arch], target)
    verify(args.arch, target)
