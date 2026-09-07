import torch
import torch.nn as nn

from src.segmentation_model import build_segmentation_model


def test_unet_output_shape_matches_input_spatial_size():
    model = build_segmentation_model(base_channels=8)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 1, 64, 64))
    assert out.shape == (2, 1, 64, 64)


def test_unet_handles_non_power_of_two_input_via_even_dims():
    # U-Net's skip connections require spatial dims divisible by 2**depth (4 pools here).
    model = build_segmentation_model(base_channels=8)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(1, 1, 96, 96))
    assert out.shape == (1, 1, 96, 96)


def test_unet_final_layer_has_no_activation():
    # Output must be raw logits (BCEWithLogitsLoss / sigmoid applied downstream),
    # not squashed into [0, 1] -- so the last op should be a plain 1x1 conv.
    model = build_segmentation_model(base_channels=8)
    assert isinstance(model.out_conv, nn.Conv2d)
    assert model.out_conv.out_channels == 1
