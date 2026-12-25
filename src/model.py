from collections import OrderedDict

import torch
import torch.nn as nn
from torchvision import models

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Architectures whose feature extractor is a torchvision-style DenseNet121
# (`model.features`), so Grad-CAM and the OOD detector treat them identically.
DENSENET_ARCHS = ("densenet121", "densenet121_cxr")
ARCHITECTURES = (*DENSENET_ARCHS, "resnet18", "rad_dino")

# TorchXRayVision's DenseNet121 trained jointly on NIH ChestX-ray14, PadChest,
# CheXpert, MIMIC-CXR, Google's NIH relabels, OpenI and the RSNA pneumonia set:
# roughly 800k chest films from many hospitals and scanners, rather than ImageNet photos.
CXR_WEIGHTS = "densenet121-res224-all"


class ToCXRRange(nn.Module):
    """Maps the pipeline's ImageNet-normalised 3-channel tensor to the
    single-channel [-1024, 1024] range the TorchXRayVision weights expect.

    Living inside `model.features` keeps every caller (transforms, Grad-CAM,
    OOD features) on the same 3-channel input contract as the other backbones.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gray = (x * self.std + self.mean).mean(dim=1, keepdim=True)
        return gray * 2048.0 - 1024.0


def _cxr_pretrained_state_dict() -> dict:
    """Backbone weights from TorchXRayVision (downloaded once to ~/.torchxrayvision)."""
    import sys

    import torchxrayvision as xrv

    # The library's download progress bar prints block characters that the
    # default Windows console codec cannot encode.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    state = xrv.models.DenseNet(weights=CXR_WEIGHTS).state_dict()
    return {k: v for k, v in state.items() if k.startswith("features.")}


def _build_densenet121_cxr(pretrained: bool) -> nn.Module:
    model = models.densenet121(weights=None)
    model.features.conv0 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    if pretrained:
        missing, unexpected = model.load_state_dict(_cxr_pretrained_state_dict(), strict=False)
        if unexpected or any(k.startswith("features.") for k in missing):
            raise RuntimeError(f"CXR weights did not match: missing={missing} unexpected={unexpected}")
    model.features = nn.Sequential(OrderedDict([("to_cxr_range", ToCXRRange()), *model.features.named_children()]))
    model.classifier = nn.Linear(model.classifier.in_features, 2)
    return model


def build_model(architecture: str = "densenet121", pretrained: bool = True) -> nn.Module:
    """Binary TB-vs-normal classifier.

    densenet121: ImageNet-pretrained, the backbone CheXNet and most published TB
    classifiers use. densenet121_cxr: the same network pretrained on ~800k chest
    X-rays from many hospitals (TorchXRayVision), which starts from radiograph
    features instead of photo features and generalises better to unseen sites.
    rad_dino: Microsoft's vision transformer for chest X-rays, which finds TB at unseen
    hospitals far better than the DenseNets (src/rad_dino.py).
    resnet18: small ImageNet baseline, used by the tests.
    """
    if architecture == "densenet121":
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, 2)
        return model

    if architecture == "densenet121_cxr":
        return _build_densenet121_cxr(pretrained)

    if architecture == "rad_dino":
        from src.rad_dino import RadDinoClassifier, load_pretrained

        model = RadDinoClassifier()
        if pretrained:
            load_pretrained(model)
        return model

    if architecture == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, 2)
        return model

    raise ValueError(f"Unknown architecture: {architecture}")
