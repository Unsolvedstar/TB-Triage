import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.model import build_model
from src.segmentation_model import build_segmentation_model


def _make_xray_png(path, size=96, seed=0, tint=None):
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(size, size), dtype=np.uint8)
    if tint is None:
        img = Image.fromarray(arr, mode="L").convert("RGB")
    else:
        rgb = np.stack([arr, arr, arr], axis=-1).astype(np.int16)
        rgb[..., 2] = np.clip(rgb[..., 2] + tint, 0, 255)
        img = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    img.save(path)
    return path


@pytest.fixture
def make_xray_png(tmp_path):
    def _make(name, **kwargs):
        return _make_xray_png(tmp_path / name, **kwargs)
    return _make


@pytest.fixture
def sample_manifest(tmp_path):
    """A tiny but valid manifest.csv with train/val/test rows for both classes."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()

    rows = []
    counter = 0
    for split, n_normal, n_tb in [("train", 4, 4), ("val", 2, 2), ("test", 2, 2)]:
        for label, label_name, n in [(0, "Normal", n_normal), (1, "Tuberculosis", n_tb)]:
            for i in range(n):
                fname = f"{label_name}-{counter}.png"
                fpath = img_dir / fname
                _make_xray_png(fpath, size=96, seed=counter)
                rows.append({"filepath": str(fpath), "label": label, "label_name": label_name, "split": split})
                counter += 1

    df = pd.DataFrame(rows)
    manifest_path = tmp_path / "manifest.csv"
    df.to_csv(manifest_path, index=False)
    return manifest_path


@pytest.fixture
def sample_segmentation_manifest(tmp_path):
    """A tiny but valid segmentation manifest.csv: synthetic images each with a
    white blob (the "lung") on a black background, plus its exact binary mask."""
    img_dir = tmp_path / "seg_images"
    mask_dir = tmp_path / "seg_masks"
    img_dir.mkdir()
    mask_dir.mkdir()

    rng = np.random.default_rng(0)
    rows = []
    for split, n in [("train", 4), ("val", 2), ("test", 2)]:
        for i in range(n):
            size = 64
            arr = np.zeros((size, size), dtype=np.uint8)
            cy, cx = rng.integers(20, 44, size=2)
            r = rng.integers(8, 16)
            yy, xx = np.ogrid[:size, :size]
            blob = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
            arr[blob] = 200

            img_path = img_dir / f"{split}_{i}.png"
            mask_path = mask_dir / f"{split}_{i}_mask.png"
            Image.fromarray(arr).save(img_path)
            Image.fromarray((blob.astype(np.uint8) * 255)).save(mask_path)

            rows.append({"image_path": str(img_path), "mask_path": str(mask_path), "split": split})

    df = pd.DataFrame(rows)
    manifest_path = tmp_path / "segmentation_manifest.csv"
    df.to_csv(manifest_path, index=False)
    return manifest_path


@pytest.fixture
def tiny_model_dir(tmp_path):
    """A models/ dir with a real (untrained) resnet18 checkpoint + matching config.json."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    model = build_model("resnet18", pretrained=False)
    torch.save(model.state_dict(), models_dir / "best_model.pt")

    config = {
        "architecture": "resnet18",
        "triage_threshold": 0.5,
        "target_sensitivity": 0.95,
        "test_auc": 0.5,
        "test_sensitivity_at_threshold": 0.5,
        "test_specificity_at_threshold": 0.5,
    }
    with open(models_dir / "config.json", "w") as f:
        json.dump(config, f)

    return models_dir


@pytest.fixture
def tiny_segmentation_model_dir(tmp_path):
    """A models/ dir with a real (untrained) small U-Net checkpoint + matching
    segmentation_config.json, mirroring tiny_model_dir's pattern for the classifier."""
    models_dir = tmp_path / "seg_models"
    models_dir.mkdir()

    model = build_segmentation_model(base_channels=4)
    torch.save(model.state_dict(), models_dir / "segmentation_model.pt")

    config = {"base_channels": 4, "img_size": 64, "val_dice": 0.5}
    with open(models_dir / "segmentation_config.json", "w") as f:
        json.dump(config, f)

    return models_dir
