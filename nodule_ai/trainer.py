from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import torch
from torch.utils.data import DataLoader, random_split

from .dataset import LIDCDataset
from .model import UNet3D
from .training import evaluate_epoch, train_epoch


@dataclass
class TrainingConfig:
    data_dir: Path
    epochs: int = 20
    batch_size: int = 1
    learning_rate: float = 1e-3
    val_split: float = 0.2
    num_workers: int = 0
    seed: int = 42
    device: str = "cuda"
    checkpoint: Path = Path("checkpoints/unet3d.pt")
    resume: Path | None = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_dataloaders(
    data_dir: Path,
    batch_size: int,
    val_split: float,
    num_workers: int,
    seed: int,
) -> Tuple[DataLoader, DataLoader]:
    dataset = LIDCDataset(data_dir, cache=False)
    if len(dataset) < 2:
        raise ValueError("Need at least 2 studies to create validation split")
    val_size = max(1, int(len(dataset) * val_split))
    train_size = len(dataset) - val_size
    if train_size == 0:
        raise ValueError("Validation split too large; no samples left for training")
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, epoch: int, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
        },
        path,
    )


def load_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, path: Path) -> int:
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    return int(checkpoint.get("epoch", 0))


def train_model(
    config: TrainingConfig,
    progress: Optional[Callable[[int, int, str, Optional[float], Optional[float]], None]] = None,
) -> Dict[str, list[float]]:
    set_seed(config.seed)
    device = torch.device(config.device)
    train_loader, val_loader = build_dataloaders(
        config.data_dir,
        config.batch_size,
        config.val_split,
        config.num_workers,
        config.seed,
    )
    model = UNet3D().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    start_epoch = 1
    if config.resume and config.resume.exists():
        start_epoch = load_checkpoint(model, optimizer, config.resume) + 1

    history: Dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")

    for epoch in range(start_epoch, config.epochs + 1):
        if progress:
            progress(epoch, config.epochs, "train", None, None)
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_loss = evaluate_epoch(model, val_loader, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if progress:
            progress(epoch, config.epochs, "val", train_loss, val_loss)

        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(model, optimizer, epoch, config.checkpoint)

    history_path = config.checkpoint.with_suffix(".history.json")
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history
