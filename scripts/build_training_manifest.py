"""
Builds the multi-source training manifest, data/processed/manifest_v2.csv.

Sources (columns: filepath,label,label_name,split,source,subgroup):

  * Kaggle TB_Chest_Radiography_Database (RSNA / Belarus / NLM-Shenzhen), with
    its original train/val/test split, so earlier numbers stay comparable.
  * Raw NLM Shenzhen set, all 662 films (the earlier perceptual-hash dedup
    wrongly dropped 565; see README). Train split only, because the Kaggle
    NLM films may be re-processed copies of some of them.
  * TBX11K (scripts/download_tbx11k_data.py): official train -> train,
    official val -> split 50/50 into val and test, stratified by group.
    Its "sick but not TB" films are labelled 0 (not TB).

Val/test films that are copies of a training film (the public sets re-package
each other, and TBX11K and the Kaggle set each contain internal duplicates)
are dropped using scripts/check_split_overlap.py's report, if present.

Montgomery and the Pakistan hospital set are deliberately NOT included: they
stay unseen external test sites (src/eval_cross_source.py).

Label semantics: 1 = TB, 0 = not TB (healthy OR other disease). `subgroup`
keeps the finer distinction so specificity on "sick but not TB" films can be
reported separately.

Usage:
    python scripts/build_training_manifest.py
"""
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SOURCES_MANIFEST = Path("data/processed/manifest_sources.csv")
SEG_POINTER = Path("data/raw/segmentation_dataset_paths.json")
TBX_POINTER = Path("data/raw/tbx11k_dataset_path.json")
OUT_PATH = Path("data/processed/manifest_v2.csv")
OVERLAP_CSV = Path("outputs/split_overlap.csv")
SEED = 42
COLUMNS = ["filepath", "label", "label_name", "split", "source", "subgroup"]

SHENZHEN_LABEL_RE = re.compile(r"_([01])\.png$", re.IGNORECASE)
TBX_GROUPS = {"healthy": 0, "sick_but_no_tb": 0, "tb": 1}


def _label_name(label: int) -> str:
    return "Tuberculosis" if label == 1 else "Normal"


def kaggle_rows(sources_manifest: pd.DataFrame) -> pd.DataFrame:
    df = sources_manifest[~sources_manifest["filepath"].str.contains("ChinaSet", regex=False)].copy()
    df["source"] = "kaggle_" + df["source"]
    df["subgroup"] = df["label"].map({0: "normal", 1: "tb"})
    return df[COLUMNS]


def shenzhen_rows(images_root: Path) -> pd.DataFrame:
    dirs = [p for p in images_root.rglob("CXR_png") if "ChinaSet" in str(p) and "__MACOSX" not in str(p)]
    rows = []
    if dirs:
        for p in sorted(dirs[0].glob("*.png")):
            m = SHENZHEN_LABEL_RE.search(p.name)
            if m:
                label = int(m.group(1))
                rows.append({"filepath": str(p), "label": label, "label_name": _label_name(label),
                             "split": "train", "source": "shenzhen", "subgroup": "tb" if label else "normal"})
    return pd.DataFrame(rows, columns=COLUMNS)


def tbx11k_rows(root: Path, seed: int = SEED) -> pd.DataFrame:
    """One row per image from the simplified release's data.csv (which repeats TB
    images once per bounding box)."""
    csvs = sorted(root.rglob("data.csv"))
    if not csvs:
        raise FileNotFoundError(f"No data.csv under {root}")
    meta = pd.read_csv(csvs[0]).drop_duplicates("fname")
    image_dir = csvs[0].parent / "images"

    df = pd.DataFrame({
        "filepath": [str(image_dir / f) for f in meta["fname"]],
        "subgroup": meta["image_type"].values,
        "official_split": meta["source"].values,
    })
    unknown = set(df["subgroup"]) - set(TBX_GROUPS)
    if unknown:
        raise ValueError(f"Unexpected TBX11K image types: {unknown}")
    df["label"] = df["subgroup"].map(TBX_GROUPS)
    df["label_name"] = df["label"].map(_label_name)
    df["source"] = "tbx11k"

    train = df[df["official_split"] == "train"].assign(split="train")
    held = df[df["official_split"] != "train"]
    val, test = train_test_split(held, test_size=0.5, stratify=held["subgroup"], random_state=seed)
    return pd.concat([train, val.assign(split="val"), test.assign(split="test")])[COLUMNS]


def build(sources_manifest: pd.DataFrame, shenzhen_root: Path | None, tbx_root: Path | None) -> pd.DataFrame:
    parts = [kaggle_rows(sources_manifest)]
    if shenzhen_root is not None:
        parts.append(shenzhen_rows(shenzhen_root))
    if tbx_root is not None:
        parts.append(tbx11k_rows(tbx_root))
    out = pd.concat(parts, ignore_index=True)
    out = out[out["filepath"].map(lambda p: Path(p).exists())]
    if out["filepath"].duplicated().any():
        raise ValueError("Duplicate file paths across sources")
    return out.reset_index(drop=True)


def drop_overlap(df: pd.DataFrame, overlap_csv: Path) -> pd.DataFrame:
    """Remove val/test films that scripts/check_split_overlap.py found to be copies of a training film.

    Runs after splitting, so no other film changes split. Training films are never dropped.
    """
    flagged = set(pd.read_csv(overlap_csv)["filepath"])
    drop = df["filepath"].isin(flagged) & (df["split"] != "train")
    print(f"Dropping {int(drop.sum())} val/test films that duplicate a training film ({overlap_csv})")
    return df[~drop].reset_index(drop=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude-overlap", default=str(OVERLAP_CSV),
                    help="output of scripts/check_split_overlap.py; its val/test films are dropped (if the file "
                         "exists). 'none' builds without exclusions, which the overlap check itself needs.")
    args = ap.parse_args()

    sources = pd.read_csv(SOURCES_MANIFEST)
    shenzhen_root = Path(json.loads(SEG_POINTER.read_text())["images_root"]) if SEG_POINTER.exists() else None
    tbx_root = Path(json.loads(TBX_POINTER.read_text())["dataset_root"]) if TBX_POINTER.exists() else None
    if tbx_root is None:
        print("TBX11K not downloaded; run scripts/download_tbx11k_data.py to add it.")

    df = build(sources, shenzhen_root, tbx_root)
    if args.exclude_overlap.lower() == "none":
        print("Overlap exclusion off (input for scripts/check_split_overlap.py).")
    elif Path(args.exclude_overlap).exists():
        df = drop_overlap(df, Path(args.exclude_overlap))
    else:
        print("No overlap report yet: after caching, run scripts/check_split_overlap.py and rebuild.")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(pd.crosstab([df["source"], df["subgroup"]], df["split"], margins=True))
    print(f"\nWrote {OUT_PATH} ({len(df)} images)")


if __name__ == "__main__":
    main()
