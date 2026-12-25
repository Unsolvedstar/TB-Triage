"""
Builds the multi-source training manifests: data/processed/manifest_v2.csv (models
v2 and v2.1) and manifest_v3.csv (model v3), which adds one source to it.

Sources (columns: filepath,label,label_name,split,source,subgroup):

  * Kaggle TB_Chest_Radiography_Database (RSNA / Belarus / NLM-Shenzhen), with
    its original train/val/test split, so earlier numbers stay comparable.
  * Raw NLM Shenzhen set, all 662 films (the earlier perceptual-hash dedup
    wrongly dropped 565; see README). Train split only, because the Kaggle
    NLM films may be re-processed copies of some of them.
  * TBX11K (scripts/download_tbx11k_data.py): official train -> train,
    official val -> split 50/50 into val and test, stratified by group.
    Its "sick but not TB" films are labelled 0 (not TB).
  * manifest_v3.csv only: 2,995 films with pneumonia or another abnormality
    from RSNA's pneumonia set (scripts/download_pneumonia_covid_data.py
    rsna_train), labelled 0 (not TB). Train split only, so val and test hold
    the same films as in manifest_v2.csv.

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
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sklearn.model_selection import train_test_split

from scripts.download_pneumonia_covid_data import rsna_table, rsna_train_films

SOURCES_MANIFEST = Path("data/processed/manifest_sources.csv")
SEG_POINTER = Path("data/raw/segmentation_dataset_paths.json")
TBX_POINTER = Path("data/raw/tbx11k_dataset_path.json")
RSNA_ROOT = Path("data/raw/rsna_train")
OUT_PATH = Path("data/processed/manifest_v2.csv")
OUT_PATH_V3 = Path("data/processed/manifest_v3.csv")
OVERLAP_CSV = Path("outputs/split_overlap.csv")
SEED = 42
COLUMNS = ["filepath", "label", "label_name", "split", "source", "subgroup"]

SHENZHEN_LABEL_RE = re.compile(r"_([01])\.png$", re.IGNORECASE)
TBX_GROUPS = {"healthy": 0, "sick_but_no_tb": 0, "tb": 1}
RSNA_GROUPS = {"Lung Opacity": "pneumonia", "No Lung Opacity / Not Normal": "other_abnormality"}
# RSNA films that probably show the same person as a val or test film: their lung crops correlate at 0.92
# or more (the measure and the limit of scripts/check_split_overlap.py).
RSNA_REPEATS = {"112bf6f9-0ac8-4ca0-a84b-ea29811fd871", "e63c36fd-cbdd-4eab-8e6f-e38b89a0d474",
                "931b6fb9-e53d-4748-8d66-0d0cf92c96ce", "81455866-90fe-4347-b355-160f0049ec78",
                "72fcb14d-5126-4976-b31f-ad2d21d2462e"}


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


def rsna_sick_rows(films: list[dict], root: Path = RSNA_ROOT) -> pd.DataFrame:
    """The downloaded films of scripts/download_pneumonia_covid_data.py's rsna_train that show pneumonia or
    another abnormality."""
    rows = [{"filepath": str(root / f"{r['patientId']}.png"), "label": 0, "label_name": _label_name(0), "split": "train",
             "source": "rsna", "subgroup": RSNA_GROUPS[r["class"]]}
            for r in films if r["class"] in RSNA_GROUPS and r["patientId"] not in RSNA_REPEATS]
    return pd.DataFrame([r for r in rows if Path(r["filepath"]).exists()], columns=COLUMNS)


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
    if RSNA_ROOT.exists():
        sick = rsna_sick_rows(rsna_train_films(rsna_table()))
        pd.concat([df, sick]).to_csv(OUT_PATH_V3, index=False)
        print(f"Wrote {OUT_PATH_V3}: the same films and {len(sick)} sick ones from RSNA")
    else:
        print(f"RSNA's sick films not downloaded, so {OUT_PATH_V3} was not written; "
              "run scripts/download_pneumonia_covid_data.py rsna_train to get them.")


if __name__ == "__main__":
    main()
