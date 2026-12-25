"""
Cheap input-quality checks that run before/alongside scoring.

These are NOT a true out-of-distribution detector -- they catch the
obvious ways a film can sit outside what the model was trained on (a colour
photo, a tiny thumbnail, a near-blank image) so a reviewer is told to
distrust the score rather than silently trusting it.
"""
import numpy as np
from PIL import Image

# Every training film was at least 512 px on its short side. v3 copes with clean films that
# are only shrunk: it flags 22% of those without TB at 512 px and 25% at 256 px (v2.1: 12%
# and 35%). But small films are often compressed too, and then it flags 85% of them
# (scripts/research/resolution_curve.py, shortcut_stress.py).
MIN_SIDE_PX = 512
MIN_CONTRAST_STD = 20.0
MAX_MEAN_SATURATION = 25.0
BORDERLINE_MARGIN = 0.07  # with v3, 21% of validation films without TB lie this close to the cut-off, as they did within 0.10 with v2.1


def assess_quality(pil_image: Image.Image) -> list[str]:
    """Return human-readable warnings; an empty list means nothing suspicious."""
    warnings = []
    w, h = pil_image.size
    if min(w, h) < MIN_SIDE_PX:
        warnings.append(f"Low resolution ({w}x{h}px, training films were 512px or more): small films are often "
                        "compressed too, and the model over-calls TB on those. Read this one yourself.")

    rgb = np.asarray(pil_image.convert("RGB"), dtype=np.float32)
    if rgb.std() < MIN_CONTRAST_STD:
        warnings.append("Very low contrast; image may be blank or badly exposed.")

    # Radiographs are effectively grayscale; a strongly coloured image is
    # probably a photo or screenshot, not a chest film.
    channel_spread = rgb.max(axis=2) - rgb.min(axis=2)
    if channel_spread.mean() > MAX_MEAN_SATURATION:
        warnings.append("Image is strongly coloured; this may not be a chest X-ray.")
    return warnings


def is_borderline(probability: float, threshold: float, margin: float = BORDERLINE_MARGIN) -> bool:
    return abs(probability - threshold) <= margin
