"""
Downloads the Mendeley Data "Dataset of Tuberculosis Chest X-rays Images"
(Kiran & Jabeen; 2,494 TB + 514 Normal chest X-rays from a local hospital in
Pakistan; CC BY 4.0; DOI 10.17632/8j2g3csprk.3) via Mendeley's public zip
endpoint -- no login or API key needed -- and extracts it under
data/raw/pakistan/. Zip members are checked for path traversal before extraction.

A fifth, geographically distinct source with BOTH classes, used by
scripts/prep_pakistan_eval.py as a cross-source evaluation set.

Usage:
    python scripts/download_pakistan_data.py
"""
import json
import urllib.request
import zipfile
from pathlib import Path

DATASET_ID, VERSION = "8j2g3csprk", 3
URL = f"https://data.mendeley.com/public-api/zip/{DATASET_ID}/download/{VERSION}"
RAW_DIR = Path("data/raw/pakistan")
ZIP_PATH = Path("data/raw/pakistan_dl/pakistan.zip")
POINTER_PATH = Path("data/raw/pakistan_dataset_path.json")


def safe_extract(zip_path: Path, dest: Path) -> None:
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for member in z.infolist():
            target = (dest / member.filename).resolve()
            if dest != target and dest not in target.parents:
                raise ValueError(f"Unsafe path in zip: {member.filename}")
        z.extractall(dest)


def main():
    ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not ZIP_PATH.exists():
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, ZIP_PATH)
    safe_extract(ZIP_PATH, RAW_DIR)

    POINTER_PATH.write_text(json.dumps({"dataset_root": str(RAW_DIR.resolve())}, indent=2))
    print(f"Extracted to {RAW_DIR}; wrote pointer file: {POINTER_PATH}")


if __name__ == "__main__":
    main()
