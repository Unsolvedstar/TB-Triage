"""
Fine-tunes an ImageNet-pretrained CNN for TB vs. Normal chest X-ray
classification, tuned as a screening/triage tool: the operating threshold
is chosen to hit a target sensitivity (default 95%) rather than the default
0.5 cutoff, because in triage a missed TB case is far costlier than a false
alarm that just gets bumped to the front of the radiologist's queue anyway.

Usage:
    python -m src.train --epochs 10 --arch densenet121
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import TBChestXrayDataset
from src.lung_crop import load_segmentation_model
from src.model import build_model

MANIFEST = "data/processed/manifest.csv"
CKPT_DIR = Path("models")
OUT_DIR = Path("outputs")


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sensitivity_at_threshold(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return sensitivity, specificity


def compute_class_weights(counts: dict) -> list:
    """[normal_weight, tb_weight] for CrossEntropyLoss, upweighting the minority (TB) class.

    Raises ValueError if either class is absent from counts, since a weight can't be
    computed from a zero-sample class.
    """
    n_normal, n_tb = counts.get(0, 0), counts.get(1, 0)
    if n_normal == 0 or n_tb == 0:
        raise ValueError(
            f"Both classes must be present to compute class weights, got Normal={n_normal}, TB={n_tb}."
        )
    return [1.0, n_normal / n_tb]


def find_threshold_for_target_sensitivity(y_true, y_prob, target_sensitivity=0.95):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    candidates = [(t, tp) for t, tp in zip(thresholds, tpr) if tp >= target_sensitivity]
    if not candidates:
        return float(thresholds[np.argmax(tpr)])
    return float(max(candidates, key=lambda c: c[0])[0])


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.numpy().tolist())
    return np.array(all_labels), np.array(all_probs)


def train(
    epochs: int,
    batch_size: int,
    lr: float,
    arch: str,
    target_sensitivity: float,
    num_workers: int,
    manifest: str = MANIFEST,
    ckpt_dir: Path = CKPT_DIR,
    out_dir: Path = OUT_DIR,
    pretrained: bool = True,
    use_lung_crop: bool = True,
    seg_ckpt_dir: Path = None,
) -> dict:
    """Runs the full fine-tune -> threshold-tune -> test-report pipeline.

    Split out from main() so tests can drive it directly against tmp paths and an
    untrained (pretrained=False) backbone, without a CLI or a network call for
    ImageNet weights. Returns the config dict it also writes to ckpt_dir/config.json.

    use_lung_crop=False (as tests do, for isolation from the real trained
    segmentation checkpoint) skips the lung-field-crop preprocessing step and
    falls back to plain border-crop + CLAHE (see src/dataset.py).
    """
    device = get_device()
    print(f"Device: {device}")

    seg_model, seg_config = None, None
    if use_lung_crop:
        seg_model, seg_config = load_segmentation_model(device=device, ckpt_dir=seg_ckpt_dir)
        print(f"Lung-crop preprocessing enabled (segmentation val_dice={seg_config['val_dice']:.4f})")

    train_ds = TBChestXrayDataset(manifest, split="train", seg_model=seg_model, seg_config=seg_config, device=device)
    val_ds = TBChestXrayDataset(manifest, split="val", seg_model=seg_model, seg_config=seg_config, device=device)
    test_ds = TBChestXrayDataset(manifest, split="test", seg_model=seg_model, seg_config=seg_config, device=device)
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}  Test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    counts = train_ds.class_counts()
    weights = compute_class_weights(counts)
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
    print(f"Class weights (normal, tb): {class_weights.tolist()}")

    model = build_model(arch, pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    ckpt_dir = Path(ckpt_dir)
    out_dir = Path(out_dir)
    ckpt_dir.mkdir(exist_ok=True, parents=True)
    out_dir.mkdir(exist_ok=True, parents=True)

    best_val_auc = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_ds)

        val_labels, val_probs = evaluate(model, val_loader, device)
        val_auc = roc_auc_score(val_labels, val_probs)
        val_sens, val_spec = sensitivity_at_threshold(val_labels, val_probs, 0.5)
        scheduler.step(val_auc)

        print(f"Epoch {epoch}: train_loss={train_loss:.4f}  val_auc={val_auc:.4f}  "
              f"val_sens@0.5={val_sens:.3f}  val_spec@0.5={val_spec:.3f}")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_auc": val_auc,
                         "val_sensitivity": val_sens, "val_specificity": val_spec})

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), ckpt_dir / "best_model.pt")
            print(f"  -> saved new best checkpoint (val_auc={val_auc:.4f})")

    with open(out_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # Reload best checkpoint, tune the triage threshold on the val set, report final test metrics.
    model.load_state_dict(torch.load(ckpt_dir / "best_model.pt", map_location=device))

    val_labels, val_probs = evaluate(model, val_loader, device)
    threshold = find_threshold_for_target_sensitivity(val_labels, val_probs, target_sensitivity)
    print(f"\nTriage threshold tuned on val set for target sensitivity "
          f"{target_sensitivity:.2f}: {threshold:.4f}")

    test_labels, test_probs = evaluate(model, test_loader, device)
    test_auc = roc_auc_score(test_labels, test_probs)
    test_sens_05, test_spec_05 = sensitivity_at_threshold(test_labels, test_probs, 0.5)
    test_sens_tuned, test_spec_tuned = sensitivity_at_threshold(test_labels, test_probs, threshold)

    print(f"\n=== Held-out test set ===")
    print(f"AUC: {test_auc:.4f}")
    print(f"@0.5 threshold      : sensitivity={test_sens_05:.3f}  specificity={test_spec_05:.3f}")
    print(f"@tuned threshold {threshold:.3f}: sensitivity={test_sens_tuned:.3f}  specificity={test_spec_tuned:.3f}")

    config = {
        "architecture": arch,
        "triage_threshold": threshold,
        "target_sensitivity": target_sensitivity,
        "test_auc": test_auc,
        "test_sensitivity_at_threshold": test_sens_tuned,
        "test_specificity_at_threshold": test_spec_tuned,
    }
    with open(ckpt_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(f"\nSaved model config + triage threshold to {ckpt_dir / 'config.json'}")

    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--arch", type=str, default="densenet121", choices=["densenet121", "resnet18"])
    parser.add_argument("--target-sensitivity", type=float, default=0.95)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--no-lung-crop", dest="use_lung_crop", action="store_false",
        help="Disable lung-field-crop preprocessing (use plain border-crop + CLAHE only)",
    )
    parser.set_defaults(use_lung_crop=True)
    parser.add_argument("--manifest", default=MANIFEST)
    parser.add_argument("--ckpt-dir", default=str(CKPT_DIR), help="Where best_model.pt + config.json are written")
    parser.add_argument("--out-dir", default=str(OUT_DIR), help="Where training_history.json is written")
    args = parser.parse_args()

    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        arch=args.arch,
        target_sensitivity=args.target_sensitivity,
        num_workers=args.num_workers,
        use_lung_crop=args.use_lung_crop,
        manifest=args.manifest,
        ckpt_dir=Path(args.ckpt_dir),
        out_dir=Path(args.out_dir),
    )


if __name__ == "__main__":
    main()
