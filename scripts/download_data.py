"""
Downloads the public TB Chest Radiography Database (Rahman et al., Qatar
University / Dhaka University / Malaysia collaboration) via kagglehub.
No Kaggle API key is required for this dataset's anonymous download path.

Composition: 3500 Normal + 700 Tuberculosis, 512x512 PNG, assembled from the
Shenzhen (NLM), Belarus, and RSNA (Radiological Society of North America)
chest X-ray sets.

Usage:
    python scripts/download_data.py
"""
import json
import kagglehub

DATASET_SLUG = "tawsifurrahman/tuberculosis-tb-chest-xray-dataset"
POINTER_PATH = "data/raw/dataset_path.json"


def main():
    path = kagglehub.dataset_download(DATASET_SLUG)
    print(f"Dataset cached at: {path}")

    with open(POINTER_PATH, "w") as f:
        json.dump({"dataset_root": path}, f, indent=2)
    print(f"Wrote pointer file: {POINTER_PATH}")


if __name__ == "__main__":
    main()
