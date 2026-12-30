import numpy as np
import pytest
from PIL import Image
from scipy.special import expit, logit
from scipy.stats import norm

from src.quality import assess_quality, contrast_and_colour, is_borderline
from src.recalibrate import AIMS, model_threshold, recalibrate_threshold, tb_films_needed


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


def test_contrast_and_colour_equal_the_plain_calculation():
    pixels = np.random.default_rng(3).integers(0, 200, (300, 260, 3), dtype=np.uint8)
    contrast, colour = contrast_and_colour(Image.fromarray(pixels))
    assert contrast == pytest.approx(pixels.std())
    assert colour == pytest.approx((pixels.max(axis=2).astype(int) - pixels.min(axis=2)).mean())


def test_is_borderline():
    assert is_borderline(0.65, 0.7)
    assert not is_borderline(0.2, 0.7)


def test_new_threshold_is_half_way_to_the_lowest_tb_score():
    y, p = [1] * 40 + [0] * 20, np.r_[np.linspace(0.3, 0.9, 40), np.linspace(0, 0.57, 20)]
    out = recalibrate_threshold(y, p, start=0.5, target_sensitivity=0.97)  # floor(41 * 0.03) = 1: the lowest, 0.3
    assert out["threshold"] == pytest.approx(expit(logit(0.3) / 2))
    out = recalibrate_threshold(y, p, start=0.5, target_sensitivity=0.90)  # floor(41 * 0.1) = 4: the 4th lowest
    assert out["threshold"] == pytest.approx(expit(logit(np.sort(p[:40])[3]) / 2))
    assert out["n_tb"] == 40 and out["n_normal"] == 20 and out["specificity"] == np.mean(p[40:] < out["threshold"])


@pytest.mark.parametrize("aim", AIMS)
def test_new_tb_films_are_found_as_often_as_aimed_for(aim):
    """At many sites that each confirm the fewest films. Taking the highest threshold that finds the aim among the
    confirmed films themselves would find too few of the next ones."""
    rng, n, found = np.random.default_rng(0), tb_films_needed(aim), []
    y, start = [1] * n + [0] * 20, expit(norm.ppf(1 - aim))  # the model's threshold is right for TB scores ~ N(0, 1)
    for _ in range(1500):
        p = expit(np.r_[rng.normal(size=n), rng.normal(-3, size=20)])
        found.append(norm.sf(logit(recalibrate_threshold(y, p, start, aim)["threshold"])))
    assert aim - 0.003 < np.mean(found) < aim + 0.02


def test_recalibrate_rejects_small_samples():
    with pytest.raises(ValueError, match="at least 20"):
        recalibrate_threshold([1, 0] * 19, [0.9, 0.1] * 19, 0.5)
    recalibrate_threshold([1, 0] * 32, [0.9, 0.1] * 32, 0.5)
    with pytest.raises(ValueError, match="97% of TB needs at least 33"):
        recalibrate_threshold([1, 0] * 32, [0.9, 0.1] * 32, 0.5, 0.97)


def test_a_score_of_zero_does_not_flag_every_film():
    out = recalibrate_threshold([1] * 20 + [0] * 20, [0.0] * 20 + [1.0] * 20, 0.2)
    assert 0 < out["threshold"] < 0.001


def test_model_threshold_for_the_share_of_tb_a_site_chooses():
    config = {"triage_threshold": 0.2, "thresholds": {"0.85": 0.5, "0.9": 0.3, "0.95": 0.2}}
    assert [model_threshold(config, aim) for aim in (0.85, 0.9, 0.92, 0.95, 0.97)] == [0.5, 0.3, 0.2, 0.2, 0.2]
    assert model_threshold({"triage_threshold": 0.2}, 0.85) == 0.2  # models before v3 have only one
