from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn


def dice_loss(pred: torch.Tensor, target: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    pred = torch.sigmoid(pred)
    intersection = (pred * target).sum(dim=(1, 2, 3, 4))
    union = pred.sum(dim=(1, 2, 3, 4)) + target.sum(dim=(1, 2, 3, 4))
    dice = (2 * intersection + epsilon) / (union + epsilon)
    return 1 - dice.mean()


def train_epoch(
    model: nn.Module,
    dataloader: Iterable[dict],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for batch in dataloader:
        volume = batch["volume"].to(device=device, dtype=torch.float32)
        mask = batch["mask"].to(device=device, dtype=torch.float32)
        optimizer.zero_grad()
        logits = model(volume)
        loss = dice_loss(logits, mask)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())
    return total_loss / max(len(dataloader), 1)


def evaluate_epoch(model: nn.Module, dataloader: Iterable[dict], device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in dataloader:
            volume = batch["volume"].to(device=device, dtype=torch.float32)
            mask = batch["mask"].to(device=device, dtype=torch.float32)
            logits = model(volume)
            loss = dice_loss(logits, mask)
            total_loss += float(loss.item())
    return total_loss / max(len(dataloader), 1)


__all__ = ["dice_loss", "train_epoch", "evaluate_epoch"]
