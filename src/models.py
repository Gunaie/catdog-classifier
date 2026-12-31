"""模型工厂：ResNet18/34 迁移学习 + SimpleCNN 对照基线，统一接口便于替换。

用法：uv run python -m src.models
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from .config import ROOT


class SimpleCNN(nn.Module):
    """经典的两层卷积网络，作为迁移学习方案的对照基线。

    fc1 输入维度由 img_size 推导（而不是写死 32*32*32），换分辨率时不会 RuntimeError。
    """

    def __init__(self, num_classes: int = 2, img_size: int = 128, dropout: float = 0.0):
        super().__init__()
        if img_size % 4 != 0:
            raise ValueError(f"simplecnn 的 img_size 需能被 4 整除，当前 {img_size}")
        feat = img_size // 4
        self.feat_dim = 32 * feat * feat
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc1 = nn.Linear(self.feat_dim, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.flatten(1)
        x = self.relu(self.fc1(self.dropout(x)))
        return self.fc2(x)


def _weights_reachable(url: str, timeout: float = 5.0) -> bool:
    """探测权重地址是否可达，避免离线环境下卡在下载超时。"""
    import urllib.request

    try:
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status == 200
    except Exception:  # noqa: BLE001 - 网络原因多种多样，统一视为不可达
        return False


def _cached_weight(url: str):
    from torch.hub import get_dir

    cached = Path(get_dir()) / "checkpoints" / Path(url).name
    return cached if cached.is_file() else None


def _local_weight(kind: str) -> Path | None:
    """本地镜像权重（由 tools/fetch_pretrained.py 下载）。"""
    path = ROOT / "weights" / f"{kind}_imagenet.pth"
    return path if path.is_file() else None


def _build_resnet(kind: str, num_classes: int, pretrained: bool, dropout: float) -> nn.Module:
    from torchvision import models as tvm

    weights = None
    local_path = _local_weight(kind) if pretrained else None
    if pretrained and local_path is None:
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if kind == "resnet18" else tvm.ResNet34_Weights.IMAGENET1K_V1
        url = weights.url
        if _cached_weight(url) is None and not _weights_reachable(url):
            from torch.hub import get_dir

            target = Path(get_dir()) / "checkpoints" / Path(url).name
            print(
                "[警告] 预训练权重不可达（download.pytorch.org 被拦截），本次改为随机初始化训练，精度会下降。\n"
                f"       恢复方式：uv run python tools/fetch_pretrained.py --arch {kind}\n"
                f"       或下载 {Path(url).name} 放到 {target}"
            )
            weights = None

    try:
        model = getattr(tvm, kind)(weights=weights)
    except Exception as exc:  # noqa: BLE001 - 离线环境下退回随机初始化
        print(f"[警告] 预训练权重加载失败({type(exc).__name__}: {exc})，改为随机初始化继续")
        model = getattr(tvm, kind)(weights=None)

    if local_path is not None:
        state = torch.load(local_path, map_location="cpu", weights_only=True)
        if "state_dict" in state:
            state = state["state_dict"]
        own = model.state_dict()
        matched = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(matched, strict=False)
        print(f"[信息] 已加载本地 ImageNet 权重 {local_path.name}（匹配 {len(matched)}/{len(own)} 个参数）")

    in_features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    return model


def build_model(
    name: str,
    num_classes: int = 2,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    dropout: float = 0.2,
    img_size: int = 128,
) -> nn.Module:
    name = name.lower()
    if name == "simplecnn":
        # 对照基线保持最简结构：不加 dropout、不加载预训练
        model = SimpleCNN(num_classes=num_classes, img_size=img_size, dropout=0.0)
    elif name in ("resnet18", "resnet34"):
        model = _build_resnet(name, num_classes, pretrained, dropout)
    else:
        raise ValueError(f"不支持的模型: {name}（可选 resnet18 / resnet34 / simplecnn）")

    if freeze_backbone:
        set_backbone_trainable(model, False)
    return model


def head_module(model: nn.Module) -> nn.Module:
    return model.fc


def set_backbone_trainable(model: nn.Module, flag: bool) -> None:
    """冻结/解冻除分类头之外的参数（SimpleCNN 视为整体，不可局部冻结）。"""
    if isinstance(model, SimpleCNN):
        backbone = [model.conv1, model.conv2]
        for module in backbone:
            for param in module.parameters():
                param.requires_grad = flag
        return

    head_ids = {id(p) for p in model.fc.parameters()}
    for param in model.parameters():
        if id(param) not in head_ids:
            param.requires_grad = flag


def set_frozen_bn_eval(model: nn.Module) -> None:
    """冻结阶段把骨干中的 BN 置为 eval，避免用当前 batch 统计量冲刷预训练均值方差。"""
    for name, module in model.named_modules():
        if name.startswith("fc"):
            continue
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and not any(
            p.requires_grad for p in module.parameters()
        ):
            module.eval()


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    params = model.parameters()
    return sum(p.numel() for p in params if p.requires_grad or not trainable_only)


def describe(model: nn.Module, img_size: int = 224) -> str:
    total = count_params(model)
    trainable = count_params(model, trainable_only=True)
    with torch.no_grad():
        out = model(torch.randn(2, 3, img_size, img_size))
    return (
        f"{model.__class__.__name__}: 参数量 {total/1e6:.2f}M（可训练 {trainable/1e6:.2f}M）, "
        f"输出 shape {tuple(out.shape)}"
    )


if __name__ == "__main__":
    for name in ("resnet18", "resnet34"):
        print(describe(build_model(name, pretrained=False), img_size=224))
    simple = build_model("simplecnn", pretrained=False, img_size=128)
    print(describe(simple, img_size=128))
