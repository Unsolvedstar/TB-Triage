"""
Builds a held-out cross-source evaluation manifest (filepath,label,label_name,
split=test) from the Pakistan hospital TB set downloaded by
scripts/download_pakistan_data.py -- a source and country absent from the
classifier's training data, with 2,494 TB cases (vs. Montgomery's 58), so
confidence intervals on cross-source metrics are far tighter.

Labels come from the folder names ("TB Chest X-rays" / "Normal Chest X-rays").
Caveat: the Normal files are named "others (N).jpg", so "Normal" here may mean
"not TB" rather than strictly healthy.

Usage:
    python scripts/prep_pakistan_eval.py
"""
import json
from pathlib import Path

import pandas as pd

POINTER_PATH = Path("data/raw/pakistan_dataset_path.json")
OUT_MANIFEST = Path("data/processed/pakistan_eval_manifest.csv")

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def collect_labeled_images(root: Path) -> pd.DataFrame:
    rows = []
    for img_path in sorted(root.rglob("*")):
        if img_path.suffix.lower() not in IMAGE_SUFFIXES or "__MACOSX" in img_path.parts:
            continue
        folder = img_path.parent.name.lower()
        if folder.startswith("tb"):
            label, label_name = 1, "Tuberculosis"
        elif folder.startswith("normal"):
            label, label_name = 0, "Normal"
        else:
            continue
        rows.append({"filepath": str(img_path), "label": label, "label_name": label_name})
    return pd.DataFrame(rows, columns=["filepath", "label", "label_name"])


def main():
    with open(POINTER_PATH) as f:
        root = Path(json.load(f)["dataset_root"])

    df = collect_labeled_images(root)
    if df.empty:
        raise ValueError(f"No labeled Pakistan images found under {root}")
    df = df.assign(split="test")

    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_MANIFEST, index=False)
    print(f"Pakistan held-out eval set: {len(df)} images "
          f"(Normal={sum(df.label == 0)}, TB={sum(df.label == 1)})")
    print(f"Wrote manifest: {OUT_MANIFEST}")


if __name__ == "__main__":
    main()
