import numpy as np
import pytest
from PIL import Image

from src.quality import assess_quality, is_borderline
from src.recalibrate import recalibrate_threshold


def _gray(size=512, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (size, size), dtype=np.uint8)).convert("RGB")


def test_clean_grayscale_has_no_warnings():
    assert assess_quality(_gray()) == []


def test_small_blank_colour_image_triggers_all_warnings():
    img = Image.new("RGB", (64, 64), (200, 20, 20))
    warnings = assess_quality(img)
    assert any("resolution" in w for w in warnings)
    assert any("coloured" in w for w in warnings)


def test_films_below_training_resolution_are_flagged():
    assert any("resolution" in w for w in assess_quality(_gray(size=384)))
    assert any("resolution" in w for w in assess_quality(_gray(size=512).resize((512, 300))))
    assert not any("resolution" in w for w in assess_quality(_gray(size=2048)))


def test_blank_image_flagged_low_contrast():
    assert any("contrast" in w for w in assess_quality(Image.new("RGB", (512, 512), (128, 128, 128))))


def test_is_borderline():
    assert is_borderline(0.65, 0.7)
    assert not is_borderline(0.2, 0.7)


def test_recalibrate_hits_target_sensitivity():
    rng = np.random.default_rng(0)
    y = np.array([1] * 40 + [0] * 40)
    p = np.concatenate([rng.uniform(0.3, 1, 40), rng.uniform(0, 0.7, 40)])
    out = recalibrate_threshold(y, p, 0.95)
    assert out["sensitivity"] >= 0.95
    assert out["n_tb"] == 40 and out["n_normal"] == 40


def test_recalibrate_rejects_small_samples():
    with pytest.raises(ValueError, match="at least"):
        recalibrate_threshold([1, 0] * 5, [0.9, 0.1] * 5)
