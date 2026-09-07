import numpy as np
import pytest
import torch

from src.gradcam import denormalize, get_target_layer, make_gradcam_overlay
from src.model import build_model


@pytest.mark.parametrize("arch", ["densenet121", "resnet18"])
def test_get_target_layer_known_architectures(arch):
    model = build_model(arch, pretrained=False)
    layer = get_target_layer(model, arch)
    assert layer is not None


def test_get_target_layer_unknown_architecture_raises():
    model = build_model("resnet18", pretrained=False)
    with pytest.raises(ValueError):
        get_target_layer(model, "not-a-real-arch")


def test_denormalize_roundtrip_range():
    tensor = torch.zeros(3, 8, 8)
    img = denormalize(tensor)
    assert img.shape == (8, 8, 3)
    assert img.min() >= 0.0 and img.max() <= 1.0


def test_make_gradcam_overlay_shape():
    model = build_model("resnet18", pretrained=False)
    model.eval()
    input_tensor = torch.randn(1, 3, 224, 224)
    rgb_image = np.random.rand(224, 224, 3).astype(np.float32)

    overlay = make_gradcam_overlay(model, "resnet18", input_tensor, rgb_image)

    assert overlay.shape == (224, 224, 3)
    assert overlay.dtype == np.uint8
