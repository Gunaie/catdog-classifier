"""训练/评估的原子步骤，供 train.py 与 evaluate.py 复用。"""

from __future__ import annotations

import torch


def _autocast(device: torch.device, enabled: bool):
    if device.type == "cuda" and enabled:
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return torch.autocast(device.type, enabled=False)


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    epochs: int,
    log_every: int = 50,
    frozen_bn_eval: bool = False,
) -> dict:
    model.train()
    if frozen_bn_eval:
        from .models import set_frozen_bn_eval

        set_frozen_bn_eval(model)

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        running_loss += loss.item()
        predicted = outputs.argmax(dim=1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        if log_every and (batch_idx + 1) % log_every == 0:
            print(
                f"  Epoch [{epoch}/{epochs}] Batch [{batch_idx + 1}/{len(loader)}] "
                f"Loss: {loss.item():.4f}",
                flush=True,
            )

    return {
        "loss": running_loss / max(1, len(loader)),
        "acc": 100.0 * correct / max(1, total),
        "num": total,
    }


@torch.inference_mode()
def evaluate(model, loader, criterion, device: torch.device, return_probs: bool = False) -> dict:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    probs_list = []
    labels_list = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item()
        predicted = outputs.argmax(dim=1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        if return_probs:
            probs_list.append(torch.softmax(outputs.float(), dim=1).cpu())
            labels_list.append(labels.cpu())

    result = {
        "loss": running_loss / max(1, len(loader)),
        "acc": 100.0 * correct / max(1, total),
        "num": total,
    }
    if return_probs:
        result["probs"] = torch.cat(probs_list) if probs_list else torch.empty(0, 2)
        result["labels"] = torch.cat(labels_list) if labels_list else torch.empty(0, dtype=torch.long)
    return result
