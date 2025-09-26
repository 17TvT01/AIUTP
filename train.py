from __future__ import annotations

import argparse
from pathlib import Path

import torch

from nodule_ai.trainer import TrainingConfig, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train lung nodule model")
    parser.add_argument("data_dir", type=Path, help="Root directory containing LIDC-style studies")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size (3D data is memory heavy)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/unet3d.pt"),
        help="Path to save best checkpoint",
    )
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Training device (cuda or cpu)",
    )
    parser.add_argument("--resume", type=Path, help="Resume from checkpoint")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainingConfig(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        val_split=args.val_split,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
        checkpoint=args.checkpoint,
        resume=args.resume,
    )
    history = train_model(config)
    print("Training complete. Loss history:")
    for i, (train_loss, val_loss) in enumerate(zip(history["train_loss"], history["val_loss"]), start=1):
        print(f"Epoch {i}: train={train_loss:.4f}, val={val_loss:.4f}")
    print(f"Best checkpoint saved at {config.checkpoint}")


if __name__ == "__main__":
    main()
