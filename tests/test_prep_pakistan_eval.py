import zipfile

import pytest

from scripts.download_pakistan_data import safe_extract
from scripts.prep_pakistan_eval import collect_labeled_images


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def test_collect_labeled_images_labels_by_folder_name(tmp_path):
    base = tmp_path / "Dataset of Tuberculosis Chest X-rays Images"
    _touch(base / "TB Chest X-rays" / "tb (1).jpg")
    _touch(base / "TB Chest X-rays" / "tb (2).jpg")
    _touch(base / "Normal Chest X-rays" / "others (1).jpg")
    _touch(base / "Normal Chest X-rays" / "notes.txt")  # not an image
    _touch(base / "Misc" / "x.jpg")  # unknown folder

    df = collect_labeled_images(tmp_path)

    assert len(df) == 3
    assert sum(df.label == 1) == 2 and sum(df.label == 0) == 1
    assert set(df.label_name) == {"Tuberculosis", "Normal"}


def test_collect_labeled_images_empty_returns_empty_frame(tmp_path):
    assert collect_labeled_images(tmp_path).empty


def test_safe_extract_rejects_path_traversal(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../evil.txt", "x")

    with pytest.raises(ValueError):
        safe_extract(bad, tmp_path / "out")

    assert not (tmp_path / "evil.txt").exists()
