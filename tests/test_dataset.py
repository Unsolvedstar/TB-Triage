import numpy as np
import torch
from PIL import Image

from src.dataset import (
    BORDER_CROP_FRACTION,
    IMG_SIZE,
    TBChestXrayDataset,
    _preprocess,
    _RandomGamma,
    build_transforms,
)


def test_preprocess_forces_grayscale():
    tinted = Image.fromarray(
        np.stack([
            np.full((100, 100), 50, dtype=np.uint8),
            np.full((100, 100), 50, dtype=np.uint8),
            np.full((100, 100), 120, dtype=np.uint8),
        ], axis=-1)
    )
    out = _preprocess(tinted)
    out_arr = np.array(out)
    assert out_arr.shape[-1] == 3
    assert np.array_equal(out_arr[..., 0], out_arr[..., 1])
    assert np.array_equal(out_arr[..., 1], out_arr[..., 2])


def test_preprocess_crops_border():
    size = 200
    img = Image.fromarray(np.zeros((size, size), dtype=np.uint8))
    out = _preprocess(img)
    expected_dy = int(size * BORDER_CROP_FRACTION)
    expected_dx = int(size * BORDER_CROP_FRACTION)
    assert out.size == (size - 2 * expected_dx, size - 2 * expected_dy)


def test_random_gamma_p1_always_changes_a_non_flat_image():
    img = Image.fromarray(np.random.randint(1, 255, (50, 50), dtype=np.uint8)).convert("RGB")
    out = _RandomGamma(gamma_range=(2.0, 2.0), p=1.0)(img)
    assert not np.array_equal(np.array(img), np.array(out))


def test_random_gamma_p0_never_changes_image():
    img = Image.fromarray(np.random.randint(1, 255, (50, 50), dtype=np.uint8)).convert("RGB")
    out = _RandomGamma(gamma_range=(2.0, 2.0), p=0.0)(img)
    assert np.array_equal(np.array(img), np.array(out))


def test_build_transforms_train_pipeline_is_picklable_for_multiprocess_loaders():
    # DataLoader(num_workers>0) pickles the transform to send it to worker
    # processes -- a closure or unpicklable state here would break silently
    # only when num_workers>0, so this is tested explicitly.
    import pickle

    pickle.loads(pickle.dumps(build_transforms(train=True)))


def test_build_transforms_output_shape():
    img = Image.fromarray(np.random.randint(0, 255, (150, 150), dtype=np.uint8)).convert("RGB")
    for train in (True, False):
        tensor = build_transforms(train=train)(img)
        assert tensor.shape == (3, IMG_SIZE, IMG_SIZE)
        assert tensor.dtype == torch.float32


def test_dataset_split_filtering_and_len(sample_manifest):
    train_ds = TBChestXrayDataset(str(sample_manifest), split="train")
    val_ds = TBChestXrayDataset(str(sample_manifest), split="val")
    test_ds = TBChestXrayDataset(str(sample_manifest), split="test")

    assert len(train_ds) == 8
    assert len(val_ds) == 4
    assert len(test_ds) == 4


def test_dataset_getitem_returns_tensor_and_label(sample_manifest):
    ds = TBChestXrayDataset(str(sample_manifest), split="train")
    image, label = ds[0]

    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, IMG_SIZE, IMG_SIZE)
    assert isinstance(label, torch.Tensor)
    assert label.dtype == torch.long
    assert label.item() in (0, 1)


def test_dataset_class_counts(sample_manifest):
    train_ds = TBChestXrayDataset(str(sample_manifest), split="train")
    counts = train_ds.class_counts()
    assert counts == {0: 4, 1: 4}


def test_dataset_unknown_split_is_empty(sample_manifest):
    ds = TBChestXrayDataset(str(sample_manifest), split="nonexistent")
    assert len(ds) == 0


def test_preprocess_without_seg_model_skips_lung_crop():
    # seg_model=None (the default) is the pre-lung-crop behavior: only
    # border-crop + CLAHE run, regardless of image content.
    size = 200
    img = Image.fromarray(np.zeros((size, size), dtype=np.uint8))
    out = _preprocess(img, seg_model=None)
    expected_dy = int(size * BORDER_CROP_FRACTION)
    expected_dx = int(size * BORDER_CROP_FRACTION)
    assert out.size == (size - 2 * expected_dx, size - 2 * expected_dy)


def test_preprocess_with_seg_model_crops_to_lung_bbox_before_border_crop(tiny_segmentation_model_dir):
    from src.lung_crop import load_segmentation_model

    seg_model, seg_config = load_segmentation_model(device=torch.device("cpu"), ckpt_dir=tiny_segmentation_model_dir)
    img = Image.fromarray(np.full((200, 200), 128, dtype=np.uint8))

    out = _preprocess(img, seg_model=seg_model, seg_config=seg_config, device=torch.device("cpu"))

    # Whatever the lung-crop bbox is, the border crop afterward still shrinks it further.
    assert out.size[0] <= 200
    assert out.size[1] <= 200


def test_dataset_getitem_works_with_seg_model_injected(sample_manifest, tiny_segmentation_model_dir):
    from src.lung_crop import load_segmentation_model

    seg_model, seg_config = load_segmentation_model(device=torch.device("cpu"), ckpt_dir=tiny_segmentation_model_dir)
    ds = TBChestXrayDataset(
        str(sample_manifest), split="train", seg_model=seg_model, seg_config=seg_config, device=torch.device("cpu")
    )

    image, label = ds[0]

    assert image.shape == (3, IMG_SIZE, IMG_SIZE)
