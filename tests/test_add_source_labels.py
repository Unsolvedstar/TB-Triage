import pandas as pd

from scripts.add_source_labels import assign_sources, holdout_manifest, url_to_source


def test_url_to_source_maps_known_urls_and_flags_unknown():
    assert url_to_source("https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/") == "rsna"
    assert url_to_source("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4256233/") == "shenzhen"
    assert url_to_source("http://tuberculosis.by/") == "belarus"
    assert url_to_source("http://example.com") == "unknown"


def test_assign_sources_uses_lookup_and_marks_raw_shenzhen_rows():
    manifest = pd.DataFrame({
        "filepath": ["C:\\x\\Normal\\Normal-1.png", "/x/ChinaSet/CXR_png/CHNCXR_0001_0.png", "/x/Normal/Normal-9.png"],
        "label": [0, 0, 0], "label_name": ["Normal"] * 3, "split": ["train"] * 3,
    })

    out = assign_sources(manifest, {"Normal-1": "rsna"})

    assert out["source"].tolist() == ["rsna", "shenzhen", "unknown"]


def test_holdout_manifest_puts_source_in_test_and_drops_other_test_rows():
    df = pd.DataFrame({
        "filepath": list("abcd"), "label": [0, 1, 0, 1],
        "label_name": ["Normal", "Tuberculosis", "Normal", "Tuberculosis"],
        "split": ["train", "train", "test", "val"],
        "source": ["rsna", "shenzhen", "rsna", "shenzhen"],
    })

    out = holdout_manifest(df, "shenzhen")

    assert set(out.loc[out["source"] == "shenzhen", "split"]) == {"test"}
    assert (out.loc[out["source"] == "rsna", "split"] == "train").all()  # old rsna test row dropped
    assert len(out) == 3
