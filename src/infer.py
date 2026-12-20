"""
Single-image triage inference: loads the trained model + tuned threshold,
scores an X-ray, and writes a Grad-CAM overlay next to it.

Usage:
    python -m src.infer --image path/to/xray.png
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.dataset import build_transforms
from src.gradcam import denormalize, make_gradcam_overlay
from src.lung_crop import load_segmentation_model
from src.model import build_model
from src.ood import extract_features, ood_score

CKPT_DIR = Path("models")


def load_model_and_config(device):
    config_path = CKPT_DIR / "config.json"
    ckpt_path = CKPT_DIR / "best_model.pt"

    if not config_path.exists():
        raise FileNotFoundError(
            f"No model config found at {config_path}. Run `python -m src.train` first."
        )
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No model checkpoint found at {ckpt_path}. Run `python -m src.train` first."
        )

    with open(config_path) as f:
        config = json.load(f)
    model = build_model(config["architecture"], pretrained=False)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device).eval()
    return model, config


def score_image(pil_image, model, device, seg_model=None, seg_config=None) -> float:
    """TB probability only (no Grad-CAM); used for batch recalibration."""
    transform = build_transforms(train=False, seg_model=seg_model, seg_config=seg_config, device=device)
    input_tensor = transform(pil_image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        return F.softmax(model(input_tensor), dim=1)[0][1].item()


def run_triage(image_path: str, model, config, device, seg_model=None, seg_config=None, ood_stats=None):
    transform = build_transforms(train=False, seg_model=seg_model, seg_config=seg_config, device=device)
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1)[0]
        tb_prob = probs[1].item()

    threshold = config["triage_threshold"]
    flagged = tb_prob >= threshold

    rgb_display = denormalize(input_tensor[0])
    overlay = make_gradcam_overlay(model, config["architecture"], input_tensor, rgb_display)

    result = {
        "tb_probability": tb_prob,
        "threshold": threshold,
        "flagged_for_priority_review": flagged,
    }
    if ood_stats is not None:
        with torch.no_grad():
            feat = extract_features(model, config["architecture"], input_tensor).cpu().numpy()
        result.update(ood_score(feat, ood_stats))
    return result, overlay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--out", type=str, default=None, help="Path to save Grad-CAM overlay PNG")
    args = parser.parse_args()

    if not Path(args.image).exists():
        raise FileNotFoundError(f"Image not found: {args.image}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_model_and_config(device)

    try:
        seg_model, seg_config = load_segmentation_model(device)
    except FileNotFoundError:
        print("Warning: no segmentation model found, running without lung-crop preprocessing.")
        seg_model, seg_config = None, None

    result, overlay = run_triage(args.image, model, config, device, seg_model=seg_model, seg_config=seg_config)

    print(json.dumps(result, indent=2))

    out_path = args.out or str(Path(args.image).with_suffix("")) + "_gradcam.png"
    Image.fromarray(overlay).save(out_path)
    print(f"Saved Grad-CAM overlay: {out_path}")


if __name__ == "__main__":
    main()
