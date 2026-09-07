import torch.nn as nn
from torchvision import models


def build_model(architecture: str = "densenet121", pretrained: bool = True) -> nn.Module:
    """Binary TB-vs-normal classifier built on an ImageNet-pretrained backbone.

    DenseNet121 is the default: it's the backbone CheXNet and most published
    TB chest X-ray classifiers use, so results are comparable to the
    literature, and it's light enough to fine-tune on a laptop CPU.
    """
    if architecture == "densenet121":
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, 2)
        return model

    if architecture == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, 2)
        return model

    raise ValueError(f"Unknown architecture: {architecture}")
