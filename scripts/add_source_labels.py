"""
Adds a per-image `source` column to the classifier manifest, derived from the
Kaggle release's own `<Class>.metadata.xlsx` files (each row records the URL
of the original source set), and prints the source x label table.

The table is the point: the label is almost perfectly confounded with source
(RSNA is Normal-only, Belarus is TB-only; only Shenzhen has both classes), so
leave-one-source-out is only well-defined for Shenzhen. `--holdout-source`
writes a manifest that holds that source out of train/val and puts it all in
"test", for use with src.eval_cross_source.

Writes data/processed/manifest_sources.csv; manifest.csv is left untouched.

Usage:
    python scripts/add_source_labels.py
    python scripts/add_source_labels.py --holdout-source shenzhen
"""
import argparse
import json
from pathlib import Path

import pandas as pd

POINTER_PATH = Path("data/raw/dataset_path.json")
MANIFEST_PATH = Path("data/processed/manifest.csv")
OUT_PATH = Path("data/processed/manifest_sources.csv")

URL_TO_SOURCE = {
    "rsna-pneumonia-detection-challenge": "rsna",
    "PMC4256233": "shenzhen",
    "tuberculosis.by": "belarus",
}
RAW_SHENZHEN_MARKER = "ChinaSet"  # rows added by scripts/add_shenzhen_training_data.py


def url_to_source(url: str) -> str:
    for needle, name in URL_TO_SOURCE.items():
        if needle in str(url):
            return name
    return "unknown"


def load_source_lookup(dataset_root: Path) -> dict:
    """Maps image stem (e.g. 'Normal-12') -> source name."""
    lookup = {}
    for cls in ("Normal", "Tuberculosis"):
        meta = pd.read_excel(dataset_root / f"{cls}.metadata.xlsx")
        for stem, url in zip(meta["FILE NAME"], meta["URL"]):
            lookup[str(stem)] = url_to_source(url)
    return lookup


def assign_sources(manifest: pd.DataFrame, lookup: dict) -> pd.DataFrame:
    def one(path):
        if RAW_SHENZHEN_MARKER in str(path):
            return "shenzhen"
        return lookup.get(Path(str(path).replace("\\", "/")).stem, "unknown")

    out = manifest.copy()
    out["source"] = out["filepath"].map(one)
    return out


def holdout_manifest(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Held-out source -> all "test"; everything else keeps train/val and its
    old test rows are dropped, so the test split is purely the unseen source."""
    out = df[(df["source"] == source) | (df["split"] != "test")].copy()
    out.loc[out["source"] == source, "split"] = "test"
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout-source", choices=sorted(set(URL_TO_SOURCE.values())))
    args = parser.parse_args()

    with open(POINTER_PATH) as f:
        root = Path(json.load(f)["dataset_root"]) / "TB_Chest_Radiography_Database"
    df = assign_sources(pd.read_csv(MANIFEST_PATH), load_source_lookup(root))

    print(pd.crosstab(df["source"], df["label_name"], margins=True))
    df.to_csv(OUT_PATH, index=False)
    print(f"\nWrote {OUT_PATH}")

    if args.holdout_source:
        held = holdout_manifest(df, args.holdout_source)
        path = OUT_PATH.with_name(f"manifest_holdout_{args.holdout_source}.csv")
        held.to_csv(path, index=False)
        print(held.groupby(["split", "label_name"]).size())
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
