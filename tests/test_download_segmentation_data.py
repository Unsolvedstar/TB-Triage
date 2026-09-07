import json

import scripts.download_segmentation_data as download_mod


def test_main_writes_pointer_file_with_both_roots(tmp_path, monkeypatch):
    monkeypatch.setattr(download_mod, "POINTER_PATH", str(tmp_path / "segmentation_dataset_paths.json"))

    calls = []

    def fake_download(slug):
        calls.append(slug)
        return f"/fake/{slug.split('/')[-1]}"

    monkeypatch.setattr(download_mod.kagglehub, "dataset_download", fake_download)

    download_mod.main()

    with open(tmp_path / "segmentation_dataset_paths.json") as f:
        pointers = json.load(f)

    assert pointers == {
        "images_root": "/fake/pulmonary-chest-xray-abnormalities",
        "shenzhen_masks_root": "/fake/shcxr-lung-mask",
    }
    assert calls == [download_mod.IMAGES_SLUG, download_mod.SHENZHEN_MASKS_SLUG]
