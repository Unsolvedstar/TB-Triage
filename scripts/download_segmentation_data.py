"""
Downloads the two public datasets used to train the lung-field segmentation
U-Net: Shenzhen + Montgomery chest X-rays (kmader/pulmonary-chest-xray-abnormalities,
which bundles Montgomery's own left/right lung masks) and a separate
Shenzhen-only lung mask set (yoctoman/shcxr-lung-mask) that pairs with the
Shenzhen images in the first dataset by filename (CHNCXR_####_#.png).

No Kaggle API key required (anonymous kagglehub download path).

Usage:
    python scripts/download_segmentation_data.py
"""
import json

import kagglehub

IMAGES_SLUG = "kmader/pulmonary-chest-xray-abnormalities"
SHENZHEN_MASKS_SLUG = "yoctoman/shcxr-lung-mask"
POINTER_PATH = "data/raw/segmentation_dataset_paths.json"


def main():
    images_root = kagglehub.dataset_download(IMAGES_SLUG)
    print(f"Shenzhen+Montgomery images cached at: {images_root}")

    shenzhen_masks_root = kagglehub.dataset_download(SHENZHEN_MASKS_SLUG)
    print(f"Shenzhen masks cached at: {shenzhen_masks_root}")

    with open(POINTER_PATH, "w") as f:
        json.dump({
            "images_root": images_root,
            "shenzhen_masks_root": shenzhen_masks_root,
        }, f, indent=2)
    print(f"Wrote pointer file: {POINTER_PATH}")


if __name__ == "__main__":
    main()
