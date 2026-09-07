import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.lung_crop import crop_to_lung_field

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# This dataset combines multiple source hospitals/scanners whose TB vs.
# Normal images are NOT evenly mixed across sources (Normal is ~88% RSNA;
# TB is entirely Belarus/NLM) -- a simple probe (mean/std/corner-brightness
# alone, no anatomy) got 0.82 AUC on this label, i.e. the raw images carry a
# strong source-artifact shortcut. Center-cropping out the outer border
# (where padding/collimation/annotation differs most by source) and
# CLAHE-normalizing contrast reduces, though does not eliminate, that
# shortcut before the classifier ever sees the image.
BORDER_CROP_FRACTION = 0.06


def _preprocess(pil_image: Image.Image, seg_model=None, seg_config=None, device=None) -> Image.Image:
    if seg_model is not None:
        pil_image = crop_to_lung_field(pil_image, seg_model, seg_config, device=device)

    img = np.array(pil_image.convert("L"))
    h, w = img.shape
    dy, dx = int(h * BORDER_CROP_FRACTION), int(w * BORDER_CROP_FRACTION)
    img = img[dy:h - dy, dx:w - dx]

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(img)

    return Image.fromarray(img).convert("RGB")


class _Preprocessor:
    """Picklable stand-in for functools.partial(_preprocess, ...), so
    build_transforms' output still works with DataLoader(num_workers>0)."""

    def __init__(self, seg_model=None, seg_config=None, device=None):
        self.seg_model = seg_model
        self.seg_config = seg_config
        self.device = device

    def __call__(self, pil_image: Image.Image) -> Image.Image:
        return _preprocess(pil_image, seg_model=self.seg_model, seg_config=self.seg_config, device=self.device)


class _RandomGamma:
    """Randomly re-maps exposure via a gamma curve. Cross-source eval
    (README: "Cross-source generalization") showed AUC collapsing from
    ~1.00 same-source to ~0.72-0.77 on an unseen hospital's scans -- plain
    brightness/contrast jitter doesn't cover the nonlinear exposure-curve
    differences real scanners/processing pipelines vary by, so this adds
    that specific axis of variation during training."""

    def __init__(self, gamma_range=(0.7, 1.4), p=0.5):
        self.gamma_range = gamma_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            img = TF.adjust_gamma(img, random.uniform(*self.gamma_range))
        return img


def build_transforms(train: bool, seg_model=None, seg_config=None, device=None) -> transforms.Compose:
    preprocess = _Preprocessor(seg_model=seg_model, seg_config=seg_config, device=device)
    if train:
        return transforms.Compose([
            preprocess,
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.25, contrast=0.25),
            _RandomGamma(gamma_range=(0.7, 1.4), p=0.5),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.3),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.1)),
        ])
    return transforms.Compose([
        preprocess,
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class TBChestXrayDataset(Dataset):
    """Reads (filepath, label, split) rows from the manifest CSV built by
    scripts/prep_data.py and serves (image_tensor, label) pairs."""

    def __init__(self, manifest_path: str, split: str, transform=None, seg_model=None, seg_config=None, device=None):
        df = pd.read_csv(manifest_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.transform = transform or build_transforms(
            train=(split == "train"), seg_model=seg_model, seg_config=seg_config, device=device
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["filepath"]).convert("RGB")
        image = self.transform(image)
        label = torch.tensor(row["label"], dtype=torch.long)
        return image, label

    def class_counts(self):
        return self.df["label"].value_counts().sort_index().to_dict()
