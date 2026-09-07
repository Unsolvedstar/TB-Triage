import numpy as np
import torch
from PIL import Image

from src.lung_crop import crop_to_lung_field, load_segmentation_model, predict_lung_bbox


def test_load_segmentation_model_returns_model_and_config(tiny_segmentation_model_dir):
    model, config = load_segmentation_model(device=torch.device("cpu"), ckpt_dir=tiny_segmentation_model_dir)

    assert not model.training  # loaded in eval mode
    assert config["base_channels"] == 4
    assert config["img_size"] == 64


def test_load_segmentation_model_missing_checkpoint_raises(tmp_path):
    try:
        load_segmentation_model(device=torch.device("cpu"), ckpt_dir=tmp_path)
        assert False, "expected FileNotFoundError"
    except FileNotFoundError as e:
        assert "segmentation" in str(e).lower()


def test_predict_lung_bbox_returns_none_when_mask_all_below_threshold(tiny_segmentation_model_dir):
    model, config = load_segmentation_model(device=torch.device("cpu"), ckpt_dir=tiny_segmentation_model_dir)
    image = Image.fromarray(np.zeros((100, 100), dtype=np.uint8))

    # An untrained U-Net's raw logits are arbitrary, but thresholding at an
    # extreme value (1.0 on a sigmoid output, which maxes out just under 1)
    # guarantees no pixel clears it, exercising the "no lung detected" path.
    bbox = predict_lung_bbox(image, model, config, device=torch.device("cpu"), threshold=1.0)

    assert bbox is None


def test_predict_lung_bbox_scales_to_original_image_size(tiny_segmentation_model_dir):
    model, config = load_segmentation_model(device=torch.device("cpu"), ckpt_dir=tiny_segmentation_model_dir)
    image = Image.fromarray(np.full((300, 200), 128, dtype=np.uint8))

    bbox = predict_lung_bbox(image, model, config, device=torch.device("cpu"), threshold=0.0)

    assert bbox is not None
    left, top, right, bottom = bbox
    assert 0 <= left < right <= 200
    assert 0 <= top < bottom <= 300


def test_crop_to_lung_field_falls_back_to_original_when_no_lung_detected(tiny_segmentation_model_dir):
    model, config = load_segmentation_model(device=torch.device("cpu"), ckpt_dir=tiny_segmentation_model_dir)
    image = Image.fromarray(np.zeros((80, 80), dtype=np.uint8))

    out = crop_to_lung_field(image, model, config, device=torch.device("cpu"), threshold=1.0)

    assert out is image


def test_crop_to_lung_field_returns_smaller_or_equal_image(tiny_segmentation_model_dir):
    model, config = load_segmentation_model(device=torch.device("cpu"), ckpt_dir=tiny_segmentation_model_dir)
    image = Image.fromarray(np.full((150, 150), 100, dtype=np.uint8))

    out = crop_to_lung_field(image, model, config, device=torch.device("cpu"), threshold=0.0)

    assert out.size[0] <= image.size[0]
    assert out.size[1] <= image.size[1]
