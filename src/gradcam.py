"""
Heatmaps so a flagged X-ray shows *where* the model saw TB-suggestive findings
(e.g. upper-lobe opacity, cavitation) — a radiologist doing priority review
needs that, not just a bare probability score.

RAD-DINO scores the lung part by part, so its heatmap is those scores. The
other networks only score the film, so theirs is worked out with Grad-CAM.
"""
import numpy as np
import torch
import cv2
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.model import DENSENET_ARCHS


def get_target_layer(model, architecture: str):
    # DenseNets: the final normalised feature map, i.e. all 1,024 channels the
    # classifier pools. The last dense layer's conv (32 channels) was used before;
    # on 197 TBX11K TB films with radiologist boxes, v2's peak hit a lesion 16% of
    # the time on it (chance 20%) vs 51% on norm5 (scripts/research/heatmap_localization.py).
    if architecture in DENSENET_ARCHS:
        return model.features.norm5
    if architecture == "resnet18":
        return model.layer4[-1]
    raise ValueError(f"Unknown architecture: {architecture}")


@torch.no_grad()
def part_heatmap(model, parts: torch.Tensor, side: int) -> np.ndarray:
    """(side, side) map in [0, 1] from RAD-DINO's part scores for one film (PartClassifier.heat)."""
    heat = model.classifier.heat(parts)[0].cpu().numpy()
    return np.clip(cv2.resize(heat, (side, side), interpolation=cv2.INTER_CUBIC), 0, 1)


def compute_cam(model, architecture: str, input_tensor: torch.Tensor, target_class: int | None = None) -> np.ndarray:
    """(H, W) heatmap in [0, 1]. target_class=None explains the highest-scoring
    class; target_class=1 always explains the TB score, which is what a reviewer
    wants to see on every film, flagged or not. RAD-DINO's always explains the TB score."""
    if architecture == "rad_dino":
        return part_heatmap(model, model.read(input_tensor)[1], input_tensor.shape[-1])
    target_layer = get_target_layer(model, architecture)
    targets = None if target_class is None else [ClassifierOutputTarget(target_class)]
    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        return cam(input_tensor=input_tensor, targets=targets)[0]


def make_gradcam_overlay(model, architecture: str, input_tensor: torch.Tensor, rgb_image: np.ndarray,
                         target_class: int | None = None) -> np.ndarray:
    """
    input_tensor: normalized (1, 3, H, W) tensor as fed to the model.
    rgb_image: (H, W, 3) float array in [0, 1], the *unnormalized* display image.
    Returns an (H, W, 3) uint8 heatmap-overlay image.
    """
    grayscale_cam = compute_cam(model, architecture, input_tensor, target_class)
    return show_cam_on_image(rgb_image, grayscale_cam, use_rgb=True)


def cam_on_film(cam: np.ndarray, box, image_size) -> np.ndarray:
    """(height, width) map in [0, 1]: a model-input-space CAM placed back on the full film.

    cam: (h, w) map over the model input; box: (left, top, right, bottom) region of the
    film that input covers; image_size: (width, height) of the film. Zero outside the box.
    """
    width, height = image_size
    left, top, right, bottom = (int(round(v)) for v in box)
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)
    full = np.zeros((height, width), dtype=np.float32)
    if right > left and bottom > top:
        full[top:bottom, left:right] = np.clip(
            cv2.resize(cam.astype(np.float32), (right - left, bottom - top), interpolation=cv2.INTER_CUBIC), 0, 1)
    return full


def heatmap_rgba(cam: np.ndarray, box, image_size) -> np.ndarray:
    """Places a model-input-space CAM back onto the full film as an RGBA layer.

    Weak activations are fully transparent so the film stays readable underneath.
    """
    full = cam_on_film(cam, box, image_size)
    colored = cv2.applyColorMap((full * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
    alpha = (np.clip((full - 0.2) / 0.8, 0, 1) ** 0.7 * 230).astype(np.uint8)
    return np.dstack([colored, alpha])


def denormalize(tensor_chw: torch.Tensor) -> np.ndarray:
    """Undo ImageNet normalization for display; returns HWC float array in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = tensor_chw.cpu() * std + mean
    img = img.clamp(0, 1).permute(1, 2, 0).numpy()
    return img
