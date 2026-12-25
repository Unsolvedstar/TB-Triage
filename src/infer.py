"""
Single-image triage inference: loads the trained model + tuned threshold,
scores an X-ray, and writes the film with its heatmap next to it.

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

from src.dataset import build_transforms, film_format, preprocess_with_box, resize_film
from src.gradcam import compute_cam, denormalize, make_gradcam_overlay, part_heatmap
from src.image_io import load_film
from src.lung_changes import has_lung_changes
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
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.to(device).eval()
    return model, config


def analyze_image(pil_image, model, config, device, seg_model=None, seg_config=None, ood_stats=None,
                  lung_check=None) -> dict:
    """Everything the worklist needs from one film, in one pass:
    TB probability, a heatmap of the TB signs over the model input, the box of
    the original film that input covers, the OOD distance when a detector is
    fitted, and the second check's answer (src/lung_changes.py) when there is one.
    Uses the same preprocessing and transform as training/evaluation."""
    architecture = config["architecture"]
    fmt = film_format(architecture)
    preprocessed, box = preprocess_with_box(pil_image.convert("RGB"), seg_model, seg_config, device, fmt.clahe)
    resized = resize_film(preprocessed, fmt.size, fmt)
    input_tensor = build_transforms(train=False, cached=True, fmt=fmt)(resized).unsqueeze(0).to(device)

    wants_features = ood_stats is not None or lung_check is not None
    if architecture == "rad_dino":  # one pass gives everything
        with torch.no_grad():
            log_odds, parts, feat = model.read(input_tensor)
        tb_prob, cam = torch.sigmoid(log_odds)[0].item(), part_heatmap(model, parts, fmt.size)
    else:
        with torch.no_grad():
            tb_prob = F.softmax(model(input_tensor), dim=1)[0][1].item()
            feat = extract_features(model, architecture, input_tensor) if wants_features else None
        cam = compute_cam(model, architecture, input_tensor, target_class=1)
    result = {"tb_probability": tb_prob, "cam": cam, "box": box, "model_input": np.asarray(resized.convert("L"))}
    if wants_features:
        feat = feat.cpu().numpy()
        if ood_stats is not None:
            result.update(ood_score(feat, ood_stats))
        if lung_check is not None:
            result["lung_changes"] = has_lung_changes(feat, lung_check)
    return result


def run_triage(film: Image.Image, model, config, device, seg_model=None, seg_config=None, ood_stats=None):
    """film: an opened film (src.image_io.load_film opens files)."""
    transform = build_transforms(train=False, seg_model=seg_model, seg_config=seg_config, device=device,
                                 fmt=film_format(config["architecture"]))
    input_tensor = transform(film.convert("RGB")).unsqueeze(0).to(device)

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
    parser.add_argument("--out", type=str, default=None, help="where to save the film with its heatmap (PNG)")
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

    film = load_film(Path(args.image).read_bytes(), args.image).image
    result, overlay = run_triage(film, model, config, device, seg_model=seg_model, seg_config=seg_config)

    print(json.dumps(result, indent=2))

    out_path = args.out or str(Path(args.image).with_suffix("")) + "_heatmap.png"
    Image.fromarray(overlay).save(out_path)
    print(f"Saved the heatmap: {out_path}")


if __name__ == "__main__":
    main()
