"""
Grad-CAM heatmaps so a flagged X-ray shows *where* the model saw
TB-suggestive findings (e.g. upper-lobe opacity, cavitation) — a radiologist
doing priority review needs that, not just a bare probability score.
"""
import numpy as np
import torch
import cv2
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from src.dataset import IMAGENET_MEAN, IMAGENET_STD


def get_target_layer(model, architecture: str):
    if architecture == "densenet121":
        return model.features.denseblock4.denselayer16.conv2
    if architecture == "resnet18":
        return model.layer4[-1]
    raise ValueError(f"Unknown architecture: {architecture}")


def make_gradcam_overlay(model, architecture: str, input_tensor: torch.Tensor, rgb_image: np.ndarray) -> np.ndarray:
    """
    input_tensor: normalized (1, 3, H, W) tensor as fed to the model.
    rgb_image: (H, W, 3) float array in [0, 1], the *unnormalized* display image.
    Returns an (H, W, 3) uint8 heatmap-overlay image.
    """
    target_layer = get_target_layer(model, architecture)
    cam = GradCAM(model=model, target_layers=[target_layer])
    grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0]  # targets=None -> highest-scoring class
    overlay = show_cam_on_image(rgb_image, grayscale_cam, use_rgb=True)
    return overlay


def denormalize(tensor_chw: torch.Tensor) -> np.ndarray:
    """Undo ImageNet normalization for display; returns HWC float array in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = tensor_chw.cpu() * std + mean
    img = img.clamp(0, 1).permute(1, 2, 0).numpy()
    return img
