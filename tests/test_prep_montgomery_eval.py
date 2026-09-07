import pandas as pd
import pytest

from scripts.prep_montgomery_eval import collect_labeled_images


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def test_collect_labeled_images_parses_filename_suffix(tmp_path):
    images_root = tmp_path / "images_root"
    cxr_dir = images_root / "some_version" / "MontgomerySet" / "CXR_png"
    _touch(cxr_dir / "MCUCXR_0001_0.png")
    _touch(cxr_dir / "MCUCXR_0002_1.png")
    _touch(cxr_dir / "MCUCXR_0003_0.png")
    _touch(cxr_dir / "Thumbs.db")  # non-matching file, should be skipped

    df = collect_labeled_images(images_root)

    assert len(df) == 3
    assert sum(df.label == 0) == 2
    assert sum(df.label == 1) == 1
    assert set(df.label_name) == {"Normal", "Tuberculosis"}


def test_collect_labeled_images_ignores_macosx_copy(tmp_path):
    images_root = tmp_path / "images_root"
    _touch(images_root / "__MACOSX" / "MontgomerySet" / "CXR_png" / "MCUCXR_0001_0.png")
    real_cxr = images_root / "real" / "MontgomerySet" / "CXR_png"
    _touch(real_cxr / "MCUCXR_0001_0.png")

    df = collect_labeled_images(images_root)

    assert len(df) == 1
    assert "__MACOSX" not in df.iloc[0]["filepath"]


def test_collect_labeled_images_empty_when_no_montgomery_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        collect_labeled_images(tmp_path)
