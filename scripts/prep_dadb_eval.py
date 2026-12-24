"""
Builds the DA/DB external test manifest (data/processed/dadb_eval_manifest.csv)
from the download made by scripts/download_dadb_data.py.

DA (JPEG) and DB (DICOM) come from two X-ray machines at the National Institute
of Tuberculosis and Respiratory Diseases, New Delhi. File names carry the label
("p" TB, "n" not TB) and the authors' own train/test split, e.g.
da_train_px12.jpg or db_test_nd3.dcm. Both splits are used here, because none
of these films was used for training.

DB's DICOMs are converted to 8-bit PNGs with the app's own DICOM reader
(src/image_io.py: modality and VOI LUTs, MONOCHROME1 inversion), so they are
scored exactly as an uploaded DICOM would be.

Usage:
    python scripts/prep_dadb_eval.py
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from PIL import Image

from src.image_io import load_film

POINTER_PATH = Path("data/raw/dadb_dataset_path.json")
PNG_DIR = Path("data/processed/dadb_png")
OUT_MANIFEST = Path("data/processed/dadb_eval_manifest.csv")
NAME_RE = re.compile(r"^(da|db)_(train|test)_([pn])", re.IGNORECASE)


def parse_name(name: str) -> tuple[str, str, int] | None:
    """('da'|'db', 'train'|'test', 1 for TB / 0 for not TB), or None if the name doesn't match."""
    m = NAME_RE.match(name)
    if not m:
        return None
    machine, split, cls = (g.lower() for g in m.groups())
    return machine, split, int(cls == "p")


def collect(images_root: Path, png_dir: Path = PNG_DIR) -> pd.DataFrame:
    rows = []
    for path in sorted(images_root.rglob("*")):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".dcm"):
            continue
        parsed = parse_name(path.name)
        if parsed is None:
            continue
        machine, orig_split, label = parsed
        if path.suffix.lower() == ".dcm":
            out = png_dir / f"{path.stem}.png"
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                load_film(path.read_bytes(), path.name).image.save(out)
            path = out
        with Image.open(path) as im:
            width, height = im.size
        rows.append({"filepath": str(path.resolve()), "label": label,
                     "label_name": "Tuberculosis" if label else "Normal", "split": "test",
                     "machine": machine, "orig_split": orig_split, "width": width, "height": height})
    return pd.DataFrame(rows)


def main():
    root = Path(json.loads(POINTER_PATH.read_text())["dataset_root"])
    df = collect(root)
    if df.empty:
        raise ValueError(f"No DA/DB images found under {root}")
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_MANIFEST, index=False)
    print(f"DA/DB external test set: {len(df)} films (TB={int(df.label.sum())}, not TB={int((df.label == 0).sum())})")
    print(pd.crosstab([df.machine, df.width.astype(str) + "x" + df.height.astype(str)], df.label_name))
    print(f"Wrote manifest: {OUT_MANIFEST}")


if __name__ == "__main__":
    main()
