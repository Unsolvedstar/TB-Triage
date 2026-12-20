"""
Merges the Pakistan hospital TB set (scripts/download_pakistan_data.py) into
the classifier manifest as new TRAIN-split rows, writing a NEW manifest
(data/processed/manifest_with_pakistan.csv) so manifest.csv and every metric
reported against its val/test splits stay unchanged.

Unlike RSNA (Normal only) and Belarus (TB only), this source contributes both
classes, which weakens the label/source confound. Images are near-duplicate
checked against the existing manifest with the same perceptual hash used for
Shenzhen. Pakistan is no longer a clean external set once trained on; use
Montgomery for cross-source evaluation of models trained with it.

Usage:
    python scripts/add_pakistan_training_data.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from scripts.add_shenzhen_training_data import DEDUPE_HAMMING_THRESHOLD, average_hash
from scripts.prep_pakistan_eval import collect_labeled_images

POINTER_PATH = Path("data/raw/pakistan_dataset_path.json")
MANIFEST_PATH = Path("data/processed/manifest.csv")
OUT_PATH = Path("data/processed/manifest_with_pakistan.csv")
# An 8x8 average-hash alone flags ~29% of Pakistan images against RSNA/Belarus/Shenzhen
# (matched pairs correlate ~0.76 vs ~0.50 for random pairs; true duplicates are >0.95),
# so a hash hit must also be confirmed by pixel correlation.
CORR_THRESHOLD = 0.95


def _thumb(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L").resize((32, 32), Image.LANCZOS), dtype=float).ravel()


def is_true_duplicate(path, existing_paths, existing_hashes) -> bool:
    dists = (existing_hashes != average_hash(path)).sum(axis=1)
    matches = np.flatnonzero(dists <= DEDUPE_HAMMING_THRESHOLD)
    if len(matches) == 0:
        return False
    a = _thumb(path)
    return any(np.corrcoef(a, _thumb(existing_paths[j]))[0, 1] >= CORR_THRESHOLD for j in matches)


def merge_pakistan(manifest: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """Appends candidates as split="train" rows, dropping confirmed duplicates of any manifest image."""
    existing = list(manifest["filepath"])
    hashes = np.array([average_hash(p) for p in existing])
    keep = [not is_true_duplicate(p, existing, hashes) for p in candidates["filepath"]]
    new_rows = candidates[keep].assign(split="train")
    return pd.concat([manifest, new_rows[manifest.columns]], ignore_index=True)


def main():
    with open(POINTER_PATH) as f:
        root = Path(json.load(f)["dataset_root"])
    manifest = pd.read_csv(MANIFEST_PATH)
    candidates = collect_labeled_images(root)

    merged = merge_pakistan(manifest, candidates)
    added = len(merged) - len(manifest)
    print(f"Pakistan candidates: {len(candidates)}; confirmed duplicates dropped: {len(candidates) - added}; added: {added}")
    print(merged.groupby(["split", "label_name"]).size())
    merged.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
