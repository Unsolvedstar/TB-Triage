import numpy as np
import pandas as pd
from PIL import Image

from scripts.add_pakistan_training_data import merge_pakistan


def _img(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (64, 64), dtype=np.uint8)).save(path)
    return str(path)


def test_merge_adds_train_rows_and_drops_duplicates(tmp_path):
    existing = _img(tmp_path / "a.png", 0)
    manifest = pd.DataFrame({
        "filepath": [existing], "label": [0], "label_name": ["Normal"], "split": ["test"],
    })
    dup = _img(tmp_path / "dup.png", 0)      # identical content to existing
    novel = _img(tmp_path / "novel.png", 1)  # different content
    candidates = pd.DataFrame({
        "filepath": [dup, novel], "label": [0, 1], "label_name": ["Normal", "Tuberculosis"],
    })

    merged = merge_pakistan(manifest, candidates)

    assert len(merged) == 2
    added = merged.iloc[1]
    assert added["filepath"] == novel and added["split"] == "train" and added["label"] == 1
    assert merged.iloc[0]["split"] == "test"  # existing rows untouched
