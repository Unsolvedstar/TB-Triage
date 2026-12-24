"""
Cheap input-quality checks that run before/alongside scoring.

These are NOT a true out-of-distribution detector -- they catch the
obvious ways a film can sit outside what the model was trained on (a colour
photo, a tiny thumbnail, a near-blank image) so a reviewer is told to
distrust the score rather than silently trusting it.
"""
import numpy as np
from PIL import Image

# Every training film was at least 512 px on its short side. Shrinking clean test
# films below that makes the model over-call TB. v2.1 (deployed, trained with 256-px
# copies) flags 12% of non-TB films at 512 px, 21% at 384, 35% at 256; v2 flagged
# 10%, 24% and 76% (scripts/research/resolution_curve.py).
MIN_SIDE_PX = 512
MIN_CONTRAST_STD = 20.0
MAX_MEAN_SATURATION = 25.0
BORDERLINE_MARGIN = 0.10


def assess_quality(pil_image: Image.Image) -> list[str]:
    """Return human-readable warnings; an empty list means nothing suspicious."""
    warnings = []
    w, h = pil_image.size
    if min(w, h) < MIN_SIDE_PX:
        warnings.append(f"Low resolution ({w}x{h}px, training films were 512px or more): "
                        "the model over-calls TB on small films, so read this one yourself.")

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
