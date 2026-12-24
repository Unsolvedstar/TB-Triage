"""
Applies the trained lung-field segmentation U-Net (src/segmentation_model.py)
to crop each chest X-ray to its predicted lung bounding box before the TB
classifier ever sees it. This removes the border/collimation/padding region
where the dataset's source-artifact shortcut lives (see README) -- the fixed
6% BORDER_CROP_FRACTION in src/dataset.py only trims a constant edge strip,
while this crops per-image to where the lungs actually are.

Falls back to the uncropped image when the segmentation model predicts no
lung pixels above threshold (e.g. a badly out-of-distribution input), rather
than cropping to an empty region or crashing.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from src.segmentation_model import build_segmentation_model

CKPT_DIR = Path("models")
PAD_FRACTION = 0.05


def load_segmentation_model(device=None, ckpt_dir=None):
    ckpt_dir = Path(ckpt_dir) if ckpt_dir is not None else CKPT_DIR
    config_path = ckpt_dir / "segmentation_config.json"
    ckpt_path = ckpt_dir / "segmentation_model.pt"

    if not config_path.exists():
        raise FileNotFoundError(
            f"No segmentation config found at {config_path}. Run `python -m src.train_segmentation` first."
        )
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No segmentation checkpoint found at {ckpt_path}. Run `python -m src.train_segmentation` first."
        )

    with open(config_path) as f:
        config = json.load(f)

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_segmentation_model(base_channels=config["base_channels"])
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.to(device).eval()
    return model, config


@torch.no_grad()
def predict_lung_bbox(pil_image, model, config, device=None, threshold: float = 0.5):
    """Returns (left, top, right, bottom) pixel coords in pil_image's own size,
    padded by PAD_FRACTION, or None if no pixel scores above threshold."""
    device = device or next(model.parameters()).device
    img_size = config["img_size"]
    orig_w, orig_h = pil_image.size

    gray = pil_image.convert("L")
    resized = TF.resize(gray, [img_size, img_size])
    tensor = TF.to_tensor(resized).unsqueeze(0).to(device)

    logits = model(tensor)
    mask = (torch.sigmoid(logits)[0, 0] > threshold).cpu().numpy()

    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None

    scale_x, scale_y = orig_w / img_size, orig_h / img_size
    left, right = xs.min() * scale_x, (xs.max() + 1) * scale_x
    top, bottom = ys.min() * scale_y, (ys.max() + 1) * scale_y

    pad_x, pad_y = (right - left) * PAD_FRACTION, (bottom - top) * PAD_FRACTION
    left = max(0, left - pad_x)
    top = max(0, top - pad_y)
    right = min(orig_w, right + pad_x)
    bottom = min(orig_h, bottom + pad_y)

    return (int(left), int(top), int(right), int(bottom))


def crop_to_lung_field(pil_image, model, config, device=None, threshold: float = 0.5):
    """Crops pil_image to its predicted lung bounding box (+ padding).
    Returns pil_image unchanged if no lung region is detected."""
    bbox = predict_lung_bbox(pil_image, model, config, device=device, threshold=threshold)
    if bbox is None:
        return pil_image
    return pil_image.crop(bbox)
