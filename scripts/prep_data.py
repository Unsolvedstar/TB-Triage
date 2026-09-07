"""
Builds a labeled manifest CSV (filepath,label,split) from the downloaded
TB_Chest_Radiography_Database, with a stratified 70/15/15 train/val/test
split so the ~5:1 Normal:TB class imbalance is preserved across splits.

Usage:
    python scripts/prep_data.py
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

POINTER_PATH = Path("data/raw/dataset_path.json")
OUT_MANIFEST = Path("data/processed/manifest.csv")
SEED = 42


def collect_labeled_images(db_dir: Path) -> pd.DataFrame:
    """Scans db_dir/{Normal,Tuberculosis}/*.png into a (filepath,label,label_name) frame."""
    rows = []
    for label_name, label in [("Normal", 0), ("Tuberculosis", 1)]:
        for img_path in sorted((db_dir / label_name).glob("*.png")):
            rows.append({"filepath": str(img_path), "label": label, "label_name": label_name})
    return pd.DataFrame(rows)


def build_manifest(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Stratified 70/15/15 train/val/test split, preserving class balance in each split.

    Raises ValueError if df is empty or missing a "label" column, since a stratified
    split is meaningless without both.
    """
    if df.empty or "label" not in df.columns:
        raise ValueError("df must be non-empty and contain a 'label' column")

    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=seed
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    return pd.concat([train_df, val_df, test_df], ignore_index=True)


def main():
    with open(POINTER_PATH) as f:
        dataset_root = Path(json.load(f)["dataset_root"])

    db_dir = dataset_root / "TB_Chest_Radiography_Database"
    df = collect_labeled_images(db_dir)
    print(f"Total images: {len(df)}  (Normal={sum(df.label==0)}, TB={sum(df.label==1)})")

    full = build_manifest(df, seed=SEED)
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(OUT_MANIFEST, index=False)

    for split_name in ("train", "val", "test"):
        split_df = full[full["split"] == split_name]
        n_tb = sum(split_df.label == 1)
        n_normal = sum(split_df.label == 0)
        print(f"{split_name:5s}: {len(split_df):5d} images  (Normal={n_normal}, TB={n_tb})")

    print(f"\nWrote manifest: {OUT_MANIFEST}")


if __name__ == "__main__":
    main()
