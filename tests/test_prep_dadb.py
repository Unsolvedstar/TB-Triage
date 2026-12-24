import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from PIL import Image

from prep_dadb_eval import collect, parse_name


def test_parse_name_reads_machine_split_and_label():
    assert parse_name("da_train_px12.jpg") == ("da", "train", 1)
    assert parse_name("da_test_nx3.jpg") == ("da", "test", 0)
    assert parse_name("db_train_p7.dcm") == ("db", "train", 1)
    assert parse_name("DB_TEST_ND25.dcm") == ("db", "test", 0)


def test_parse_name_rejects_other_files():
    assert parse_name("readme.txt") is None
    assert parse_name("dc_train_p1.jpg") is None
    assert parse_name("da_val_p1.jpg") is None


def test_collect_labels_every_film_as_external_test(tmp_path):
    images = tmp_path / "images" / "da"
    images.mkdir(parents=True)
    for name in ["da_train_px1.jpg", "da_test_nx1.jpg", "notes.jpg"]:
        Image.new("L", (64, 48), 128).save(images / name)

    df = collect(tmp_path, png_dir=tmp_path / "png").sort_values("label").reset_index(drop=True)

    assert len(df) == 2  # notes.jpg is skipped
    assert df.label.tolist() == [0, 1]
    assert df.label_name.tolist() == ["Normal", "Tuberculosis"]
    assert set(df.split) == {"test"}  # the authors' train films are unseen by our models too
    assert df.orig_split.tolist() == ["test", "train"]
    assert (df.width == 64).all() and (df.height == 48).all()
