import pytest
import torch

from src.model import build_model


@pytest.mark.parametrize("arch", ["densenet121", "resnet18"])
def test_build_model_output_shape(arch):
    model = build_model(arch, pretrained=False)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 2)


def test_build_model_unknown_architecture_raises():
    with pytest.raises(ValueError):
        build_model("not-a-real-arch", pretrained=False)


def test_build_model_default_architecture_is_densenet121():
    model = build_model(pretrained=False)
    assert model.classifier.out_features == 2
