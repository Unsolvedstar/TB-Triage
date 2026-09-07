"""
Adds the raw NLM Shenzhen chest X-ray set (326 Normal + 336 TB, already
downloaded locally by scripts/download_segmentation_data.py for lung-mask
training) into the TB classifier's training manifest as new train-split
rows -- extra source-diverse data aimed at the cross-source generalization
gap documented in the README ("Cross-source generalization").

Shenzhen may already be PARTIALLY represented in the combined Kaggle
dataset (its own README credits the "NLM Shenzhen set" as one of 4 source
sets it was assembled from), so before adding anything this script checks
every raw Shenzhen image against every image already in manifest.csv via a
cheap perceptual hash (8x8 average-hash) and drops any near-duplicate --
new rows are only added for images that are provably NOT already in the
manifest, in ANY split, so no image can end up on both sides of the
train/val/test boundary.

New rows are added to the "train" split only, so the existing val/test
splits -- and every metric already reported against them -- are unchanged.

Usage:
    python scripts/add_shenzhen_training_data.py
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

POINTER_PATH = Path("data/raw/segmentation_dataset_paths.json")
MANIFEST_PATH = Path("data/processed/manifest.csv")
BACKUP_PATH = Path("data/processed/manifest_pre_shenzhen.csv")
HASH_SIZE = 8
DEDUPE_HAMMING_THRESHOLD = 5

LABEL_RE = re.compile(r"_([01])\.png$", re.IGNORECASE)


def average_hash(image_path, hash_size: int = HASH_SIZE) -> np.ndarray:
    """8x8 perceptual average-hash: robust to resizing/re-encoding (which is
    exactly what the combined Kaggle release does to its source images), so
    it can catch duplicates that an exact byte/pixel match would miss."""
    img = Image.open(image_path).convert("L").resize((hash_size, hash_size), Image.LANCZOS)
    arr = np.array(img, dtype=np.float64)
    return (arr > arr.mean()).flatten()


def find_shenzhen_images(images_root: Path) -> list:
    cxr_dirs = [p for p in images_root.rglob("CXR_png") if "ChinaSet" in str(p)]
    if not cxr_dirs:
        raise FileNotFoundError(f"Could not find a Shenzhen CXR_png directory under {images_root}")
    return sorted(p for p in cxr_dirs[0].glob("*.png") if LABEL_RE.search(p.name))


def dedupe_against_manifest(candidate_paths: list, existing_paths, threshold: int = DEDUPE_HAMMING_THRESHOLD) -> list:
    """Returns the subset of candidate_paths with no near-duplicate (Hamming
    distance <= threshold, out of HASH_SIZE**2 bits) among existing_paths."""
    existing_hashes = np.array([average_hash(p) for p in existing_paths])

    novel = []
    for path in candidate_paths:
        h = average_hash(path)
        if existing_hashes.size == 0 or (existing_hashes != h).sum(axis=1).min() > threshold:
            novel.append(path)
    return novel


def build_new_rows(paths: list) -> pd.DataFrame:
    rows = []
    for path in paths:
        label = int(LABEL_RE.search(path.name).group(1))
        label_name = "Tuberculosis" if label == 1 else "Normal"
        rows.append({"filepath": str(path), "label": label, "label_name": label_name, "split": "train"})
    return pd.DataFrame(rows)


def main():
    with open(POINTER_PATH) as f:
        images_root = Path(json.load(f)["images_root"])

    shenzhen_paths = find_shenzhen_images(images_root)
    print(f"Found {len(shenzhen_paths)} labeled raw Shenzhen images")

    manifest_df = pd.read_csv(MANIFEST_PATH)
    manifest_df.to_csv(BACKUP_PATH, index=False)
    print(f"Backed up current manifest to {BACKUP_PATH} ({len(manifest_df)} rows)")

    print("Hashing against existing manifest to exclude any already-included duplicates...")
    novel_paths = dedupe_against_manifest(shenzhen_paths, manifest_df["filepath"])
    n_dupes = len(shenzhen_paths) - len(novel_paths)
    print(f"{len(novel_paths)} genuinely new images ({n_dupes} near-duplicates of existing manifest images excluded)")

    new_rows = build_new_rows(novel_paths)
    combined = pd.concat([manifest_df, new_rows], ignore_index=True)
    combined.to_csv(MANIFEST_PATH, index=False)

    print(f"\nAdded to train split: {len(new_rows)} images "
          f"(Normal={sum(new_rows.label == 0)}, TB={sum(new_rows.label == 1)})")
    print(f"New manifest total: {len(combined)} images (val/test splits unchanged)")
    print(f"Wrote: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
