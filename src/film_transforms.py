"""
Whole-film changes that mimic the X-ray machine rather than the patient, used to
train and stress-test the classifier against acquisition cues.

Each function takes and returns a PIL film (returned as RGB, as the app pipeline
expects). Filter sizes are given at a 512-px reference and scaled to the film's
longer side, so a change acts on the same anatomy at any resolution: TBX11K films
are 512 px, Shenzhen and DA/DB films 2,000-3,000 px.
"""
import zlib

import cv2
import numpy as np
from PIL import Image

REF_PX = 512

# Training copies (scripts/linear_probe.py --sharp-copies): unsharp mask with these
# ranges, drawn per film. On scripts/research/sharpness_by_class.py's measure, amount
# ~0.2 is the gap between TBX11K normals and TB films (median 2.5 vs 2.9), and between
# TBX11K and the sharpest external machine (DA/DB "DB" normals, 2.95); amount 1.0
# nearly doubles it.
SHARPEN_SIGMA_REF = (1.0, 3.0)
SHARPEN_AMOUNT = (0.1, 1.5)


def _gray(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), np.float32)


def _to_film(a: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8)).convert("RGB")


def _sigma(a: np.ndarray, sigma_ref: float) -> float:
    return sigma_ref * max(a.shape) / REF_PX


def shrink(img: Image.Image, longest: int) -> Image.Image:
    scale = longest / max(img.size)
    return img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.BILINEAR)


def unsharp(img: Image.Image, sigma_ref: float, amount: float) -> Image.Image:
    """img + amount * (img - gaussian_blur(img)), blur sigma in px at the 512-px reference."""
    a = _gray(img)
    return _to_film(a + amount * (a - cv2.GaussianBlur(a, (0, 0), _sigma(a, sigma_ref))))


def processed_look(img: Image.Image) -> Image.Image:
    """Multi-frequency post-processing of the kind digital machines apply: a strong
    large-scale local-contrast boost, then fine edge enhancement. Never used for
    training (a held-out check that sharpness robustness generalises)."""
    a = _gray(img)
    a = a + 0.8 * (a - cv2.GaussianBlur(a, (0, 0), _sigma(a, 16.0)))
    a = np.clip(a, 0, 255)
    return _to_film(a + 0.6 * (a - cv2.GaussianBlur(a, (0, 0), _sigma(a, 0.8))))


def film_rng(path: str) -> np.random.Generator:
    """Per-film generator seeded from the path, so a film's copy is the same in every run."""
    return np.random.default_rng(zlib.crc32(str(path).encode()))


def random_sharpen(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    return unsharp(img, rng.uniform(*SHARPEN_SIGMA_REF), rng.uniform(*SHARPEN_AMOUNT))
