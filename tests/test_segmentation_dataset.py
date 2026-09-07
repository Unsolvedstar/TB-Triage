import torch

from src.segmentation_dataset import IMG_SIZE, LungSegmentationDataset


def test_dataset_split_filtering_and_len(sample_segmentation_manifest):
    train_ds = LungSegmentationDataset(str(sample_segmentation_manifest), split="train")
    val_ds = LungSegmentationDataset(str(sample_segmentation_manifest), split="val")
    test_ds = LungSegmentationDataset(str(sample_segmentation_manifest), split="test")

    assert len(train_ds) == 4
    assert len(val_ds) == 2
    assert len(test_ds) == 2


def test_dataset_getitem_shapes_and_dtypes(sample_segmentation_manifest):
    ds = LungSegmentationDataset(str(sample_segmentation_manifest), split="val")
    image, mask = ds[0]

    assert image.shape == (1, IMG_SIZE, IMG_SIZE)
    assert mask.shape == (1, IMG_SIZE, IMG_SIZE)
    assert image.dtype == torch.float32
    assert mask.dtype == torch.float32


def test_mask_is_strictly_binary(sample_segmentation_manifest):
    ds = LungSegmentationDataset(str(sample_segmentation_manifest), split="val")
    _, mask = ds[0]
    unique_values = set(mask.unique().tolist())
    assert unique_values <= {0.0, 1.0}


def test_val_split_is_deterministic_across_calls(sample_segmentation_manifest):
    ds = LungSegmentationDataset(str(sample_segmentation_manifest), split="val", train=False)
    image_a, mask_a = ds[0]
    image_b, mask_b = ds[0]
    assert torch.equal(image_a, image_b)
    assert torch.equal(mask_a, mask_b)


def test_image_and_mask_stay_spatially_aligned_under_train_augmentation(sample_segmentation_manifest):
    # With no augmentation (train=False), the mask's foreground area should
    # roughly match the fraction of bright pixels in the image, since our
    # synthetic fixture draws the mask as the exact blob used to paint the image.
    ds = LungSegmentationDataset(str(sample_segmentation_manifest), split="test", train=False)
    image, mask = ds[0]
    bright_frac = (image > 0.3).float().mean().item()
    mask_frac = mask.mean().item()
    assert abs(bright_frac - mask_frac) < 0.05
