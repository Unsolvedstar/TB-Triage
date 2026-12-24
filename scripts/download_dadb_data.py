"""
Downloads the DA and DB TB chest X-ray sets (Chauhan et al., "Role of Gist and
PHOG Features in Computer-Aided Diagnosis of Tuberculosis without Segmentation",
PLoS One 2014) in their Kaggle release, vbookshelf/da-and-db-tb-chest-x-ray-datasets,
via kagglehub (anonymous; no API key needed). About 2.2 GB.

278 films (125 TB, 153 not TB) from two digital X-ray machines at the National
Institute of Tuberculosis and Respiratory Diseases, New Delhi: DA as JPEG, DB
as DICOM. TB and non-TB films share each machine, so, like Montgomery, the set
tests TB detection without a "which hospital" shortcut. Too small to matter for
training, it is used as an external test site (scripts/prep_dadb_eval.py).
Licence: not stated; the authors released it publicly on SourceForge (tbxpredict).

Usage:
    python scripts/download_dadb_data.py
"""
import json
from pathlib import Path

HANDLE = "vbookshelf/da-and-db-tb-chest-x-ray-datasets"
POINTER_PATH = Path("data/raw/dadb_dataset_path.json")


def main():
    import kagglehub

    root = kagglehub.dataset_download(HANDLE)
    POINTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    POINTER_PATH.write_text(json.dumps({"dataset_root": str(root)}, indent=2))
    print(f"DA/DB cached at {root}; wrote pointer file: {POINTER_PATH}")


if __name__ == "__main__":
    main()
