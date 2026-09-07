"""PyTorch Dataset for lung-field segmentation: reads (image_path, mask_path,
split) rows from a manifest CSV and serves paired (image_tensor, mask_tensor).
"""
import random

import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

IMG_SIZE = 256


def _paired_transform(image: Image.Image, mask: Image.Image, train: bool):
    image = TF.resize(image, [IMG_SIZE, IMG_SIZE])
    mask = TF.resize(mask, [IMG_SIZE, IMG_SIZE], interpolation=TF.InterpolationMode.NEAREST)

    if train:
        if random.random() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        angle = random.uniform(-10, 10)
        image = TF.rotate(image, angle)
        mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST)

    image_tensor = TF.to_tensor(image)
    mask_tensor = TF.to_tensor(mask)
    mask_tensor = (mask_tensor > 0.5).float()

    return image_tensor, mask_tensor


class LungSegmentationDataset(Dataset):
    """Reads (image_path, mask_path, split) rows from the segmentation manifest
    CSV and serves (image_tensor, mask_tensor) pairs, both (1, IMG_SIZE, IMG_SIZE)."""

    def __init__(self, manifest_path: str, split: str, train: bool = None):
        df = pd.read_csv(manifest_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.train = train if train is not None else (split == "train")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("L")
        mask = Image.open(row["mask_path"]).convert("L")
        return _paired_transform(image, mask, train=self.train)
