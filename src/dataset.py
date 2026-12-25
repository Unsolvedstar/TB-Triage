import random
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.lung_crop import predict_lung_bbox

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


class FilmFormat(NamedTuple):
    """How a network wants the lung crop."""
    size: int = IMG_SIZE  # side of the network's input, in pixels
    clahe: bool = True  # even out the contrast first
    stored: int = IMG_SIZE  # side of the prepared films in the cache (src/preprocess_cache.py)


# RAD-DINO learned from films with their own contrast, and finds TB better without CLAHE (README, experiment 11).
FORMATS = {"rad_dino": FilmFormat(size=280, clahe=False, stored=518)}


def film_format(architecture: str) -> FilmFormat:
    return FORMATS.get(architecture, FilmFormat())


def resize_film(film: Image.Image, side: int, fmt: FilmFormat) -> Image.Image:
    """The prepared film as a square of `side` pixels. RAD-DINO's films go through the size they are
    stored at, so a film uploaded to the app gets exactly the pixels a training film got."""
    if film.size == (side, side):
        return film
    if fmt.clahe:
        return film.resize((side, side), Image.BILINEAR)
    img = np.asarray(film.convert("L"))
    for px in dict.fromkeys((fmt.stored, side)):
        if img.shape != (px, px):
            img = cv2.resize(img, (px, px), interpolation=cv2.INTER_AREA if min(img.shape) >= px else cv2.INTER_CUBIC)
    return Image.fromarray(img).convert("RGB")


def even_contrast(img: np.ndarray) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)


def preprocess_with_box(pil_image: Image.Image, seg_model=None, seg_config=None, device=None, clahe: bool = True):
    """Lung crop -> border crop -> CLAHE. Also returns the (left, top, right, bottom)
    box of the original image that the output covers, so a heatmap computed on the
    model input can be drawn back onto the full film."""
    left, top = 0, 0
    if seg_model is not None:
        bbox = predict_lung_bbox(pil_image, seg_model, seg_config, device=device)
        if bbox is not None:
            pil_image = pil_image.crop(bbox)
            left, top = bbox[0], bbox[1]

    img = np.array(pil_image.convert("L"))
    h, w = img.shape
    dy, dx = int(h * BORDER_CROP_FRACTION), int(w * BORDER_CROP_FRACTION)
    img = img[dy:h - dy, dx:w - dx]

    if clahe:
        img = even_contrast(img)

    box = (left + dx, top + dy, left + w - dx, top + h - dy)
    return Image.fromarray(img).convert("RGB"), box


def _preprocess(pil_image: Image.Image, seg_model=None, seg_config=None, device=None, clahe: bool = True) -> Image.Image:
    return preprocess_with_box(pil_image, seg_model, seg_config, device, clahe)[0]


class _Preprocessor:
    """Picklable stand-in for functools.partial(_preprocess, ...), so
    build_transforms' output still works with DataLoader(num_workers>0)."""

    def __init__(self, seg_model=None, seg_config=None, device=None, clahe: bool = True):
        self.seg_model = seg_model
        self.seg_config = seg_config
        self.device = device
        self.clahe = clahe

    def __call__(self, pil_image: Image.Image) -> Image.Image:
        return _preprocess(pil_image, seg_model=self.seg_model, seg_config=self.seg_config, device=self.device,
                           clahe=self.clahe)


class _Resizer:
    """Picklable resize_film(..., fmt)."""

    def __init__(self, fmt: FilmFormat):
        self.fmt = fmt

    def __call__(self, film: Image.Image) -> Image.Image:
        return resize_film(film, self.fmt.size, self.fmt)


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


def build_transforms(train: bool, seg_model=None, seg_config=None, device=None,
                     cached: bool = False, fmt: FilmFormat = FilmFormat()) -> transforms.Compose:
    """cached=True: input is already preprocessed (src/preprocess_cache.py), so only the
    steps after that are applied."""
    head = [] if cached else [_Preprocessor(seg_model=seg_model, seg_config=seg_config, device=device, clahe=fmt.clahe)]
    head.append(_Resizer(fmt))
    if train:
        return transforms.Compose([
            *head,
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
        *head,
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class TBChestXrayDataset(Dataset):
    """Reads (filepath, label, split) rows from the manifest CSV built by
    scripts/prep_data.py and serves (image_tensor, label) pairs."""

    def __init__(self, manifest_path: str, split: str, transform=None, seg_model=None, seg_config=None, device=None,
                 cache_dir=None, augment=None, fmt: FilmFormat = FilmFormat()):
        """cache_dir: read preprocessed images built by src/preprocess_cache.py instead of
        running segmentation + CLAHE on every load. augment defaults to split == "train".
        fmt: film_format(architecture) of the network the films are for."""
        df = pd.read_csv(manifest_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.transform = transform or build_transforms(
            train=(split == "train") if augment is None else augment,
            seg_model=seg_model, seg_config=seg_config, device=device, cached=self.cache_dir is not None, fmt=fmt,
        )

    def __len__(self):
        return len(self.df)

    def _load(self, filepath) -> Image.Image:
        if self.cache_dir is not None:
            from src.preprocess_cache import cache_path

            cached = cache_path(filepath, self.cache_dir)
            if not cached.exists():
                raise FileNotFoundError(f"{filepath} is not in the preprocessing cache {self.cache_dir}; "
                                        "build it with `python -m src.preprocess_cache`.")
            return Image.open(cached).convert("RGB")
        return Image.open(filepath).convert("RGB")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = self.transform(self._load(row["filepath"]))
        label = torch.tensor(row["label"], dtype=torch.long)
        return image, label

    def class_counts(self):
        return self.df["label"].value_counts().sort_index().to_dict()
