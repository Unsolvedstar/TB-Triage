import pandas as pd
import pytest

from scripts.prep_data import build_manifest, collect_labeled_images


def _make_df(n_normal, n_tb):
    rows = [{"filepath": f"normal_{i}.png", "label": 0, "label_name": "Normal"} for i in range(n_normal)]
    rows += [{"filepath": f"tb_{i}.png", "label": 1, "label_name": "Tuberculosis"} for i in range(n_tb)]
    return pd.DataFrame(rows)


def test_build_manifest_assigns_all_three_splits():
    df = _make_df(n_normal=50, n_tb=50)
    manifest = build_manifest(df)
    assert set(manifest["split"]) == {"train", "val", "test"}
    assert len(manifest) == len(df)


def test_build_manifest_split_proportions_roughly_70_15_15():
    df = _make_df(n_normal=200, n_tb=200)
    manifest = build_manifest(df)
    counts = manifest["split"].value_counts()
    total = len(manifest)
    assert counts["train"] / total == pytest.approx(0.70, abs=0.02)
    assert counts["val"] / total == pytest.approx(0.15, abs=0.02)
    assert counts["test"] / total == pytest.approx(0.15, abs=0.02)


def test_build_manifest_preserves_class_balance_per_split():
    df = _make_df(n_normal=100, n_tb=20)  # 5:1 imbalance, like the real dataset
    manifest = build_manifest(df)
    for split in ("train", "val", "test"):
        split_df = manifest[manifest["split"] == split]
        ratio = (split_df["label"] == 0).sum() / (split_df["label"] == 1).sum()
        assert ratio == pytest.approx(5.0, abs=1.0)


def test_build_manifest_is_deterministic():
    df = _make_df(n_normal=40, n_tb=40)
    first = build_manifest(df, seed=42)
    second = build_manifest(df, seed=42)
    pd.testing.assert_frame_equal(
        first.sort_values("filepath").reset_index(drop=True),
        second.sort_values("filepath").reset_index(drop=True),
    )


def test_build_manifest_rejects_empty_dataframe():
    with pytest.raises(ValueError):
        build_manifest(pd.DataFrame())


def test_collect_labeled_images(tmp_path):
    normal_dir = tmp_path / "Normal"
    tb_dir = tmp_path / "Tuberculosis"
    normal_dir.mkdir()
    tb_dir.mkdir()
    (normal_dir / "Normal-1.png").touch()
    (normal_dir / "Normal-2.png").touch()
    (tb_dir / "Tuberculosis-1.png").touch()
    (tb_dir / "not_a_png.txt").touch()

    df = collect_labeled_images(tmp_path)

    assert len(df) == 3
    assert sum(df.label == 0) == 2
    assert sum(df.label == 1) == 1
