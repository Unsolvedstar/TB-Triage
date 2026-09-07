import numpy as np
import pandas as pd
import pytest
from PIL import Image

from scripts.prep_segmentation_data import (
    build_manifest,
    collect_montgomery_pairs,
    collect_shenzhen_pairs,
    _merge_left_right_mask,
)


def _save(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    return path


def test_merge_left_right_mask_takes_union(tmp_path):
    left = np.zeros((10, 10), dtype=np.uint8)
    left[:, :5] = 255
    right = np.zeros((10, 10), dtype=np.uint8)
    right[:, 5:] = 255

    left_path = _save(tmp_path / "left.png", left)
    right_path = _save(tmp_path / "right.png", right)
    out_path = tmp_path / "merged.png"

    _merge_left_right_mask(left_path, right_path, out_path)

    merged = np.array(Image.open(out_path))
    assert (merged == 255).all()


def test_collect_shenzhen_pairs_matches_by_filename_and_dedupes(tmp_path):
    images_root = tmp_path / "images_root"
    china_cxr = images_root / "ChinaSet_AllFiles" / "CXR_png"
    _save(china_cxr / "CHNCXR_0001_0.png", np.zeros((8, 8), dtype=np.uint8))
    _save(china_cxr / "CHNCXR_0002_1.png", np.zeros((8, 8), dtype=np.uint8))
    # An image with no matching mask should be silently skipped.
    _save(china_cxr / "CHNCXR_0003_0.png", np.zeros((8, 8), dtype=np.uint8))

    masks_root = tmp_path / "masks_root"
    _save(masks_root / "mask" / "CHNCXR_0001_0_mask.png", np.zeros((8, 8), dtype=np.uint8))
    _save(masks_root / "mask" / "CHNCXR_0002_1_mask.png", np.zeros((8, 8), dtype=np.uint8))
    # Duplicate nested copy, as the real archive ships (mask/ and mask/mask/).
    _save(masks_root / "mask" / "mask" / "CHNCXR_0001_0_mask.png", np.zeros((8, 8), dtype=np.uint8))

    pairs = collect_shenzhen_pairs(images_root, masks_root)

    assert len(pairs) == 2
    assert all(p["source"] == "shenzhen" for p in pairs)
    stems = {p["image_path"].split("\\")[-1].split("/")[-1] for p in pairs}
    assert stems == {"CHNCXR_0001_0.png", "CHNCXR_0002_1.png"}


def test_collect_montgomery_pairs_merges_masks(tmp_path, monkeypatch):
    import scripts.prep_segmentation_data as prep_mod
    monkeypatch.setattr(prep_mod, "MERGED_MASK_DIR", tmp_path / "merged_out")

    images_root = tmp_path / "images_root"
    mont = images_root / "MontgomerySet"
    _save(mont / "CXR_png" / "MCUCXR_0001_0.png", np.zeros((8, 8), dtype=np.uint8))
    left = np.zeros((8, 8), dtype=np.uint8)
    left[:, :4] = 255
    right = np.zeros((8, 8), dtype=np.uint8)
    right[:, 4:] = 255
    _save(mont / "ManualMask" / "leftMask" / "MCUCXR_0001_0.png", left)
    _save(mont / "ManualMask" / "rightMask" / "MCUCXR_0001_0.png", right)

    pairs = collect_montgomery_pairs(images_root)

    assert len(pairs) == 1
    assert pairs[0]["source"] == "montgomery"
    merged = np.array(Image.open(pairs[0]["mask_path"]))
    assert (merged == 255).all()


def test_collect_montgomery_pairs_skips_missing_masks(tmp_path, monkeypatch):
    import scripts.prep_segmentation_data as prep_mod
    monkeypatch.setattr(prep_mod, "MERGED_MASK_DIR", tmp_path / "merged_out")

    images_root = tmp_path / "images_root"
    mont = images_root / "MontgomerySet"
    _save(mont / "CXR_png" / "MCUCXR_0002_0.png", np.zeros((8, 8), dtype=np.uint8))
    # No corresponding left/right masks written.

    pairs = collect_montgomery_pairs(images_root)
    assert pairs == []


def test_build_manifest_assigns_splits_and_preserves_source_balance():
    pairs = (
        [{"image_path": f"s{i}.png", "mask_path": f"sm{i}.png", "source": "shenzhen"} for i in range(60)]
        + [{"image_path": f"m{i}.png", "mask_path": f"mm{i}.png", "source": "montgomery"} for i in range(20)]
    )
    manifest = build_manifest(pairs)

    assert set(manifest["split"]) == {"train", "val", "test"}
    assert len(manifest) == 80
    for split in ("train", "val", "test"):
        split_df = manifest[manifest["split"] == split]
        assert set(split_df["source"]) <= {"shenzhen", "montgomery"}


def test_build_manifest_rejects_empty_pairs():
    with pytest.raises(ValueError):
        build_manifest([])
