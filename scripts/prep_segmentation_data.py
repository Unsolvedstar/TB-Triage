"""
Builds a labeled manifest CSV (image_path,mask_path,source,split) for lung-field
segmentation training, pairing:

- Shenzhen images (ChinaSet_AllFiles/CXR_png/CHNCXR_####_#.png) with the
  separately-sourced Shenzhen lung masks (CHNCXR_####_#_mask.png), matched by
  filename stem.
- Montgomery images (MontgomerySet/CXR_png/MCUCXR_####_#.png) with their
  bundled left+right lung masks, merged into one binary mask per image
  (Montgomery ships left/right separately; the classifier crop needs both
  lungs in one box).

Usage:
    python scripts/prep_segmentation_data.py
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

POINTER_PATH = Path("data/raw/segmentation_dataset_paths.json")
OUT_MANIFEST = Path("data/processed/segmentation_manifest.csv")
MERGED_MASK_DIR = Path("data/processed/montgomery_merged_masks")
SEED = 42


def _find_dir(root: Path, name: str) -> Path:
    matches = [p for p in root.rglob(name) if p.is_dir()]
    if not matches:
        raise FileNotFoundError(f"Could not find a directory named '{name}' under {root}")
    return matches[0]


def collect_shenzhen_pairs(images_root: Path, masks_root: Path) -> list:
    china_cxr_dir = [p for p in images_root.rglob("CXR_png") if "ChinaSet" in str(p)][0]

    mask_files = {}
    for mask_path in masks_root.rglob("*_mask.png"):
        stem = mask_path.stem.replace("_mask", "")
        mask_files.setdefault(stem, mask_path)  # dedupe the archive's duplicated mask/mask/ copy

    pairs = []
    for img_path in sorted(china_cxr_dir.glob("*.png")):
        mask_path = mask_files.get(img_path.stem)
        if mask_path is not None:
            pairs.append({"image_path": str(img_path), "mask_path": str(mask_path), "source": "shenzhen"})
    return pairs


def _merge_left_right_mask(left_path: Path, right_path: Path, out_path: Path) -> Path:
    left = np.array(Image.open(left_path).convert("L"))
    right = np.array(Image.open(right_path).convert("L"))
    merged = np.maximum(left, right)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(merged).save(out_path)
    return out_path


def collect_montgomery_pairs(images_root: Path) -> list:
    montgomery_dir = _find_dir(images_root, "MontgomerySet")
    cxr_dir = montgomery_dir / "CXR_png"
    left_dir = montgomery_dir / "ManualMask" / "leftMask"
    right_dir = montgomery_dir / "ManualMask" / "rightMask"

    pairs = []
    for img_path in sorted(cxr_dir.glob("*.png")):
        left_path = left_dir / img_path.name
        right_path = right_dir / img_path.name
        if not (left_path.exists() and right_path.exists()):
            continue
        merged_path = MERGED_MASK_DIR / img_path.name
        _merge_left_right_mask(left_path, right_path, merged_path)
        pairs.append({"image_path": str(img_path), "mask_path": str(merged_path), "source": "montgomery"})
    return pairs


def build_manifest(pairs: list, seed: int = SEED):
    import pandas as pd

    df = pd.DataFrame(pairs)
    if df.empty:
        raise ValueError("No image/mask pairs found -- check the dataset paths.")

    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["source"], random_state=seed)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["source"], random_state=seed)

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    return pd.concat([train_df, val_df, test_df], ignore_index=True)


def main():
    with open(POINTER_PATH) as f:
        pointers = json.load(f)
    images_root = Path(pointers["images_root"])
    masks_root = Path(pointers["shenzhen_masks_root"])

    pairs = collect_shenzhen_pairs(images_root, masks_root) + collect_montgomery_pairs(images_root)
    print(f"Shenzhen pairs: {sum(1 for p in pairs if p['source'] == 'shenzhen')}")
    print(f"Montgomery pairs: {sum(1 for p in pairs if p['source'] == 'montgomery')}")

    manifest = build_manifest(pairs)
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(OUT_MANIFEST, index=False)

    for split_name in ("train", "val", "test"):
        split_df = manifest[manifest["split"] == split_name]
        print(f"{split_name:5s}: {len(split_df):4d} pairs "
              f"(shenzhen={sum(split_df.source=='shenzhen')}, montgomery={sum(split_df.source=='montgomery')})")

    print(f"\nWrote manifest: {OUT_MANIFEST}")


if __name__ == "__main__":
    main()
