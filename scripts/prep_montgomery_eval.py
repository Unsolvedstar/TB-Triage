"""
Builds a held-out cross-source evaluation manifest (filepath,label,label_name,
split=test) from the NLM Montgomery County chest X-ray set -- a genuinely
different source than any of the 4 sources in the main TB classifier's
training data (Belarus, RSNA, NIAID India, NLM Shenzhen; see README), so
evaluating on it directly answers "does the classifier generalize across
sources, or is it still riding the source-artifact shortcut" -- something a
same-source-mixed train/val/test split can never reveal.

Reuses the images already downloaded by scripts/download_segmentation_data.py
(no new download needed). Montgomery's own filename convention encodes the
label directly: MCUCXR_####_0.png = Normal, MCUCXR_####_1.png = abnormal
(TB), per the NLM-MontgomeryCXRSet-ReadMe bundled with the dataset.

Usage:
    python scripts/prep_montgomery_eval.py
"""
import json
import re
from pathlib import Path

import pandas as pd

POINTER_PATH = Path("data/raw/segmentation_dataset_paths.json")
OUT_MANIFEST = Path("data/processed/montgomery_eval_manifest.csv")

LABEL_RE = re.compile(r"_([01])\.png$", re.IGNORECASE)


def collect_labeled_images(images_root: Path) -> pd.DataFrame:
    montgomery_dirs = [
        p for p in images_root.rglob("MontgomerySet") if p.is_dir() and "__MACOSX" not in str(p)
    ]
    if not montgomery_dirs:
        raise FileNotFoundError(f"Could not find a MontgomerySet directory under {images_root}")
    cxr_dir = montgomery_dirs[0] / "CXR_png"

    rows = []
    for img_path in sorted(cxr_dir.glob("*.png")):
        match = LABEL_RE.search(img_path.name)
        if not match:
            continue
        label = int(match.group(1))
        label_name = "Tuberculosis" if label == 1 else "Normal"
        rows.append({"filepath": str(img_path), "label": label, "label_name": label_name})
    return pd.DataFrame(rows)


def main():
    with open(POINTER_PATH) as f:
        images_root = Path(json.load(f)["images_root"])

    df = collect_labeled_images(images_root)
    if df.empty:
        raise ValueError(f"No labeled Montgomery images found under {images_root}")
    df = df.assign(split="test")

    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_MANIFEST, index=False)

    print(f"Montgomery held-out eval set: {len(df)} images "
          f"(Normal={sum(df.label == 0)}, TB={sum(df.label == 1)})")
    print(f"Wrote manifest: {OUT_MANIFEST}")


if __name__ == "__main__":
    main()
