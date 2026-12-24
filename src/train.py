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
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import TBChestXrayDataset
from src.lung_crop import load_segmentation_model
from src.model import ARCHITECTURES, DENSENET_ARCHS, build_model

MANIFEST = "data/processed/manifest.csv"
EXTERNAL_SETS = {
    "montgomery": "data/processed/montgomery_eval_manifest.csv",
    "pakistan": "data/processed/pakistan_eval_manifest.csv",
    "india_dadb": "data/processed/dadb_eval_manifest.csv",  # scripts/prep_dadb_eval.py
}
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


def freeze_trunk(model, arch: str, until: str | None) -> int:
    """Freeze every DenseNet feature module before `until` (e.g. "denseblock4").

    On a CPU the backward pass dominates; training only the last dense block
    (plus the head) is ~3x faster than full fine-tuning, and with a backbone
    already pretrained on chest X-rays it is also the less overfit-prone choice.
    Returns how many leading `model.features` children are frozen.
    """
    if until is None:
        return 0
    if arch not in DENSENET_ARCHS:
        raise ValueError("freeze_until is only supported for DenseNet architectures")
    names = [n for n, _ in model.features.named_children()]
    if until not in names:
        raise ValueError(f"freeze_until must be one of {names}")
    k = names.index(until)
    for _, module in list(model.features.named_children())[:k]:
        for p in module.parameters():
            p.requires_grad = False
    return k


def forward_with_frozen_trunk(model, x, n_frozen: int):
    """Same output as model(x); the frozen prefix runs without autograd."""
    if n_frozen == 0:
        return model(x)
    children = list(model.features.children())
    with torch.no_grad():
        for m in children[:n_frozen]:
            x = m(x)
    for m in children[n_frozen:]:
        x = m(x)
    x = F.adaptive_avg_pool2d(F.relu(x), 1).flatten(1)
    return model.classifier(x)


def _set_train_mode(model, n_frozen: int):
    """Train mode, except that partial fine-tuning keeps every BatchNorm's running statistics fixed.

    Partial fine-tuning starts from a head fitted (by the linear probe) to eval-mode features. Letting
    the trainable block's BatchNorms switch to batch statistics shifts those features at step one (on the
    CXR backbone the TB logit moved from -4 to -52 on average) and the head is wrecked before it can adapt.
    The BatchNorm scale/shift parameters still train.
    """
    model.train()
    if n_frozen:
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()


def evaluate_external(model, device, cache_dir, threshold: float, seg_model=None, seg_config=None,
                      batch_size: int = 32, num_workers: int = 0, n_boot: int = 1000) -> dict:
    """Scores every external-site manifest that exists; returns {name: score_report}."""
    from src.evaluation import score_report

    out = {}
    for name, path in EXTERNAL_SETS.items():
        if not Path(path).exists():
            continue
        ds = TBChestXrayDataset(path, split="test", seg_model=seg_model, seg_config=seg_config, device=device,
                                cache_dir=cache_dir)
        labels, probs = evaluate(model, DataLoader(ds, batch_size=batch_size, num_workers=num_workers), device)
        out[name] = score_report(labels, probs, threshold, n_boot)
    return out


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
    cache_dir: str | None = None,
    freeze_until: str | None = None,
    init_from: str | None = None,
    weight_decay: float = 0.0,
    cosine: bool = False,
    eval_external: bool = False,
    version: str | None = None,
    n_boot: int = 1000,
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
    if use_lung_crop and cache_dir is None:
        seg_model, seg_config = load_segmentation_model(device=device, ckpt_dir=seg_ckpt_dir)
        print(f"Lung-crop preprocessing enabled (segmentation val_dice={seg_config['val_dice']:.4f})")

    if cache_dir is not None:
        print(f"Reading preprocessed images from {cache_dir}")
    ds_kw = dict(seg_model=seg_model, seg_config=seg_config, device=device, cache_dir=cache_dir)
    train_ds = TBChestXrayDataset(manifest, split="train", **ds_kw)
    val_ds = TBChestXrayDataset(manifest, split="val", **ds_kw)
    test_ds = TBChestXrayDataset(manifest, split="test", **ds_kw)
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}  Test: {len(test_ds)}")

    loader_kw = dict(num_workers=num_workers, persistent_workers=num_workers > 0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, **loader_kw)

    counts = train_ds.class_counts()
    weights = compute_class_weights(counts)
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
    print(f"Class weights (normal, tb): {class_weights.tolist()}")

    model = build_model(arch, pretrained=pretrained and init_from is None)
    if init_from:
        model.load_state_dict(torch.load(init_from, map_location="cpu", weights_only=True))
        print(f"Initialised from {init_from}")
    model.to(device)
    n_frozen = freeze_trunk(model, arch, freeze_until)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in trainable):,} of {sum(p.numel() for p in model.parameters()):,}")
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    if weight_decay or cosine:
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(trainable, lr=lr)
    steps_total = max(1, epochs * len(train_loader))
    warmup = min(200, steps_total // 10)
    if cosine:
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / max(1, warmup)) *
                                                      0.5 * (1 + math.cos(math.pi * min(1.0, step / steps_total))))
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    ckpt_dir = Path(ckpt_dir)
    out_dir = Path(out_dir)
    ckpt_dir.mkdir(exist_ok=True, parents=True)
    out_dir.mkdir(exist_ok=True, parents=True)

    best_val_auc = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        _set_train_mode(model, n_frozen)
        running_loss = 0.0
        t0 = time.time()
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", mininterval=30):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = forward_with_frozen_trunk(model, images, n_frozen)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            if cosine:
                scheduler.step()
            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_ds)

        val_labels, val_probs = evaluate(model, val_loader, device)
        val_auc = roc_auc_score(val_labels, val_probs)
        val_sens, val_spec = sensitivity_at_threshold(val_labels, val_probs, 0.5)
        if not cosine:
            scheduler.step(val_auc)

        print(f"Epoch {epoch}: train_loss={train_loss:.4f}  val_auc={val_auc:.4f}  "
              f"val_sens@0.5={val_sens:.3f}  val_spec@0.5={val_spec:.3f}  ({(time.time() - t0) / 60:.1f} min)",
              flush=True)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_auc": val_auc,
                         "val_sensitivity": val_sens, "val_specificity": val_spec})

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), ckpt_dir / "best_model.pt")
            print(f"  -> saved new best checkpoint (val_auc={val_auc:.4f})")

    with open(out_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # Reload best checkpoint, tune the triage threshold on the val set, report final test metrics.
    model.load_state_dict(torch.load(ckpt_dir / "best_model.pt", map_location=device, weights_only=True))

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
    if version:
        config["version"] = version
    if cache_dir is not None or freeze_until or init_from or eval_external:
        df = pd.read_csv(manifest)
        train_rows = df[df["split"] == "train"]
        config["training"] = {
            "method": "fine_tune" + (f" (frozen before {freeze_until})" if freeze_until else ""),
            "manifest": str(manifest),
            "epochs": epochs,
            "best_val_auc": best_val_auc,
            "n_train": int(len(train_rows)),
            "sources": train_rows["source"].value_counts().to_dict() if "source" in train_rows else None,
        }

    if eval_external:
        from src.evaluation import auc_within_sources, score_report, summary_line

        groups = None
        if "subgroup" in test_ds.df:
            groups = (test_ds.df["source"] + "/" + test_ds.df["subgroup"]).to_numpy()
        card = {"internal_test": score_report(test_labels, test_probs, threshold, n_boot, subgroups=groups)}
        if "source" in test_ds.df:
            card["internal_test"]["auc_within_source"] = auc_within_sources(
                test_labels, test_probs, test_ds.df["source"].to_numpy(), n_boot)
        card.update(evaluate_external(model, device, cache_dir, threshold, seg_model, seg_config,
                                      batch_size=batch_size * 2, num_workers=num_workers, n_boot=n_boot))
        with open(ckpt_dir / "model_card.json", "w") as f:
            json.dump(card, f, indent=2)
        print()
        for name, r in card.items():
            print(summary_line(name, r))

    with open(ckpt_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(f"\nSaved model config + triage threshold to {ckpt_dir / 'config.json'}")

    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--arch", type=str, default="densenet121", choices=list(ARCHITECTURES))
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
    parser.add_argument("--cache-dir", help="Preprocessed-image cache from src.preprocess_cache (much faster)")
    parser.add_argument("--freeze-until", help="Freeze DenseNet features before this block, e.g. denseblock4")
    parser.add_argument("--init-from", help="Initialise from this checkpoint (e.g. a linear-probe model)")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--cosine", action="store_true", help="AdamW + warmup/cosine LR schedule")
    parser.add_argument("--eval-external", action="store_true", help="Score external sites, write model_card.json")
    parser.add_argument("--version", help="Version label stored in config.json and shown in the app")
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
        cache_dir=args.cache_dir,
        freeze_until=args.freeze_until,
        init_from=args.init_from,
        weight_decay=args.weight_decay,
        cosine=args.cosine,
        eval_external=args.eval_external,
        version=args.version,
    )


if __name__ == "__main__":
    main()
