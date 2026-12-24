import numpy as np
from PIL import Image

from src.film_transforms import film_rng, processed_look, random_sharpen, shrink, unsharp


def _film(size=(300, 200), seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(128, 30, size[::-1]).clip(0, 255).astype(np.uint8)
    return Image.fromarray(a)


def _detail(img):
    a = np.asarray(img.convert("L"), np.float32)
    return np.abs(np.diff(a, axis=1)).mean()


def test_unsharp_amount_zero_is_identity_and_positive_amount_sharpens():
    film = _film()
    assert np.array_equal(np.asarray(unsharp(film, 2.0, 0.0).convert("L")), np.asarray(film))
    assert _detail(unsharp(film, 2.0, 1.0)) > _detail(film) * 1.2


def test_outputs_are_rgb_and_keep_size():
    film = _film()
    for out in (unsharp(film, 1.5, 0.7), processed_look(film), random_sharpen(film, film_rng("a.png"))):
        assert out.mode == "RGB" and out.size == film.size


def test_random_sharpen_is_fixed_per_path():
    film = _film()
    a = np.asarray(random_sharpen(film, film_rng("x/1.png")))
    b = np.asarray(random_sharpen(film, film_rng("x/1.png")))
    c = np.asarray(random_sharpen(film, film_rng("x/2.png")))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_shrink_sets_longer_side():
    assert shrink(_film((1000, 600)), 256).size == (256, 154)


def test_probe_copy_kinds_keep_cached_lowres_store():
    from scripts.linear_probe import COPIES

    # v2.1 was trained on data/cache/features/<tag>_down256.npz, films picked with seed 0.
    assert COPIES["lowres"][0] == "down256" and COPIES["lowres"][2] == 0
    assert COPIES["sharp"][0] != COPIES["lowres"][0]


def test_prevalence_weights_match_tb_share_and_keep_total():
    from scripts.linear_probe import prevalence_weights

    y = np.array([1] * 1000 + [0] * 1000)
    w = prevalence_weights(y, 0.14)
    assert np.isclose(w[y == 1].sum() / w.sum(), 0.14)
    assert np.isclose(w.sum(), len(y))
