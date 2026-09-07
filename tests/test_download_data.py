import json

import scripts.download_data as download_data_mod


def test_main_writes_pointer_file(tmp_path, monkeypatch):
    monkeypatch.setattr(download_data_mod, "POINTER_PATH", str(tmp_path / "dataset_path.json"))
    monkeypatch.setattr(download_data_mod.kagglehub, "dataset_download", lambda slug: "/fake/cache/path")

    download_data_mod.main()

    with open(tmp_path / "dataset_path.json") as f:
        pointer = json.load(f)
    assert pointer == {"dataset_root": "/fake/cache/path"}


def test_main_calls_kagglehub_with_correct_slug(tmp_path, monkeypatch):
    monkeypatch.setattr(download_data_mod, "POINTER_PATH", str(tmp_path / "dataset_path.json"))
    calls = []
    monkeypatch.setattr(
        download_data_mod.kagglehub, "dataset_download", lambda slug: calls.append(slug) or "/x"
    )

    download_data_mod.main()

    assert calls == [download_data_mod.DATASET_SLUG]
