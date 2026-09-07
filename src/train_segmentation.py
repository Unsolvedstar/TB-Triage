"""
Trains the lung-field segmentation U-Net on paired chest-X-ray/lung-mask
data (Shenzhen + Montgomery), tracking validation Dice and saving the best
checkpoint. This model is what src/lung_crop.py runs before the TB
classifier ever sees an image -- see README for why.

Usage:
    python -m src.train_segmentation --epochs 15
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.segmentation_dataset import IMG_SIZE, LungSegmentationDataset
from src.segmentation_model import build_segmentation_model

MANIFEST = "data/processed/segmentation_manifest.csv"
CKPT_DIR = Path("models")
OUT_DIR = Path("outputs")


def dice_coefficient(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> float:
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()
    intersection = (preds * targets).sum(dim=(1, 2, 3))
    union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = (2 * intersection + eps) / (union + eps)
    return dice.mean().item()


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    intersection = (probs * targets).sum(dim=(1, 2, 3))
    union = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()


def combined_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """BCE handles per-pixel classification; Dice directly optimizes the overlap
    metric we actually evaluate on and is far less sensitive to the foreground
    (lung) vs. background pixel-count imbalance than BCE alone."""
    return F.binary_cross_entropy_with_logits(logits, targets) + dice_loss(logits, targets)


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    dices = []
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        dices.append(dice_coefficient(logits, masks))
    return sum(dices) / len(dices) if dices else 0.0


def train(
    epochs: int,
    batch_size: int,
    lr: float,
    base_channels: int,
    num_workers: int,
    manifest: str = MANIFEST,
    ckpt_dir: Path = CKPT_DIR,
    out_dir: Path = OUT_DIR,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = LungSegmentationDataset(manifest, split="train")
    val_ds = LungSegmentationDataset(manifest, split="val")
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = build_segmentation_model(base_channels=base_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    ckpt_dir = Path(ckpt_dir)
    out_dir = Path(out_dir)
    ckpt_dir.mkdir(exist_ok=True, parents=True)
    out_dir.mkdir(exist_ok=True, parents=True)

    best_val_dice = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, masks in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = combined_loss(logits, masks)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_ds)
        val_dice = evaluate(model, val_loader, device)
        print(f"Epoch {epoch}: train_loss={train_loss:.4f}  val_dice={val_dice:.4f}")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_dice": val_dice})

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), ckpt_dir / "segmentation_model.pt")
            print(f"  -> saved new best checkpoint (val_dice={val_dice:.4f})")

    with open(out_dir / "segmentation_training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    config = {"base_channels": base_channels, "img_size": IMG_SIZE, "val_dice": best_val_dice}
    with open(ckpt_dir / "segmentation_config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(f"\nSaved segmentation model config to {ckpt_dir / 'segmentation_config.json'}")

    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        base_channels=args.base_channels,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
