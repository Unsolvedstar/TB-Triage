"""
Cheap input-quality checks that run before/alongside scoring.

These are NOT a true out-of-distribution detector -- they catch the
obvious ways a film can sit outside what the model was trained on (a colour
photo, a tiny thumbnail, a near-blank image) so a reviewer is told to
distrust the score rather than silently trusting it.
"""
import numpy as np
from PIL import Image, ImageChops, ImageStat

# Every training film was at least 512 px on its short side. v3 copes with clean films that
# are only shrunk: it flags 22% of those without TB at 512 px and 25% at 256 px (v2.1: 12%
# and 35%). But small films are often compressed too, and then it flags 85% of them
# (scripts/research/resolution_curve.py, shortcut_stress.py).
MIN_SIDE_PX = 512
MIN_CONTRAST_STD = 20.0
MAX_MEAN_SATURATION = 25.0
BORDERLINE_MARGIN = 0.07  # with v3, 21% of validation films without TB lie this close to the cut-off, as they did within 0.10 with v2.1


def contrast_and_colour(pil_image: Image.Image) -> tuple[float, float]:
    """The spread of the pixel values, and the mean gap between a pixel's strongest and weakest colour.

    Worked out from Pillow's counts of each value: as an array of decimals, a full-size film took two
    seconds and 240 MB for each step."""
    rgb = pil_image.convert("RGB")
    counts, values = np.reshape(rgb.histogram(), (3, 256)).sum(axis=0), np.arange(256)
    contrast = np.sqrt(np.average((values - np.average(values, weights=counts)) ** 2, weights=counts))
    r, g, b = rgb.split()
    strongest = ImageChops.lighter(ImageChops.lighter(r, g), b)
    weakest = ImageChops.darker(ImageChops.darker(r, g), b)
    return float(contrast), ImageStat.Stat(ImageChops.subtract(strongest, weakest)).mean[0]


def assess_quality(pil_image: Image.Image) -> list[str]:
    """Return human-readable warnings; an empty list means nothing suspicious."""
    warnings = []
    w, h = pil_image.size
    if min(w, h) < MIN_SIDE_PX:
        warnings.append(f"Low resolution ({w}x{h}px, training films were 512px or more): small films are often "
                        "compressed too, and the model over-calls TB on those. Read this one yourself.")

    contrast, colour = contrast_and_colour(pil_image)
    if contrast < MIN_CONTRAST_STD:
        warnings.append("Very low contrast; image may be blank or badly exposed.")

    # Radiographs are effectively grayscale; a strongly coloured image is
    # probably a photo or screenshot, not a chest film.
    if colour > MAX_MEAN_SATURATION:
        warnings.append("Image is strongly coloured; this may not be a chest X-ray.")
    return warnings


def is_borderline(probability: float, threshold: float, margin: float = BORDERLINE_MARGIN) -> bool:
    return abs(probability - threshold) <= margin
