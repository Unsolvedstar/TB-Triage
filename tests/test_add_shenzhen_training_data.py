import numpy as np
import pandas as pd
import pytest
from PIL import Image

from scripts.add_shenzhen_training_data import (
    average_hash,
    build_new_rows,
    dedupe_against_manifest,
    find_shenzhen_images,
)


def _save(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    return path


def test_find_shenzhen_images_filters_to_labeled_pngs(tmp_path):
    images_root = tmp_path / "images_root"
    cxr_dir = images_root / "ChinaSet_AllFiles" / "ChinaSet_AllFiles" / "CXR_png"
    _save(cxr_dir / "CHNCXR_0001_0.png", np.zeros((8, 8), dtype=np.uint8))
    _save(cxr_dir / "CHNCXR_0002_1.png", np.zeros((8, 8), dtype=np.uint8))
    (cxr_dir / "Thumbs.db").touch()

    paths = find_shenzhen_images(images_root)

    assert len(paths) == 2
    assert all(p.suffix == ".png" for p in paths)


def test_find_shenzhen_images_raises_if_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_shenzhen_images(tmp_path)


def test_average_hash_identical_images_hash_equal(tmp_path):
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (64, 64), dtype=np.uint8)
    p1 = _save(tmp_path / "a.png", arr)
    p2 = _save(tmp_path / "b.png", arr)

    assert np.array_equal(average_hash(p1), average_hash(p2))


def test_average_hash_survives_resize_like_the_real_dedup_case(tmp_path):
    # The combined Kaggle release resizes source images to 512x512 -- the
    # hash needs to be robust to that resize, not just exact-byte matches.
    rng = np.random.default_rng(1)
    arr = rng.integers(0, 255, (300, 300), dtype=np.uint8)
    original = _save(tmp_path / "orig.png", arr)

    resized_arr = np.array(Image.fromarray(arr).resize((512, 512), Image.LANCZOS))
    resized = _save(tmp_path / "resized.png", resized_arr)

    h1, h2 = average_hash(original), average_hash(resized)
    hamming = (h1 != h2).sum()
    assert hamming <= 5  # same threshold used by dedupe_against_manifest


def test_dedupe_against_manifest_drops_exact_duplicate(tmp_path):
    rng = np.random.default_rng(2)
    dup_arr = rng.integers(0, 255, (64, 64), dtype=np.uint8)
    existing = _save(tmp_path / "existing.png", dup_arr)
    candidate_dup = _save(tmp_path / "candidate_dup.png", dup_arr)

    distinct_arr = rng.integers(0, 255, (64, 64), dtype=np.uint8)
    # Ensure genuinely different from dup_arr (guard against rare RNG collision).
    distinct_arr[0, 0] = 0 if dup_arr[0, 0] != 0 else 255
    candidate_novel = _save(tmp_path / "candidate_novel.png", distinct_arr)

    novel = dedupe_against_manifest([candidate_dup, candidate_novel], [existing])

    assert candidate_novel in novel
    assert candidate_dup not in novel


def test_dedupe_against_manifest_keeps_all_when_manifest_empty(tmp_path):
    arr = np.random.default_rng(3).integers(0, 255, (32, 32), dtype=np.uint8)
    candidate = _save(tmp_path / "candidate.png", arr)

    novel = dedupe_against_manifest([candidate], [])

    assert novel == [candidate]


def test_build_new_rows_parses_label_and_assigns_train_split(tmp_path):
    normal_path = tmp_path / "CHNCXR_0001_0.png"
    tb_path = tmp_path / "CHNCXR_0002_1.png"
    normal_path.touch()
    tb_path.touch()

    df = build_new_rows([normal_path, tb_path])

    assert set(df["split"]) == {"train"}
    assert dict(zip(df["filepath"], df["label"])) == {str(normal_path): 0, str(tb_path): 1}
    assert dict(zip(df["filepath"], df["label_name"])) == {
        str(normal_path): "Normal",
        str(tb_path): "Tuberculosis",
    }
