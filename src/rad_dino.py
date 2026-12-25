"""
RAD-DINO, the image network behind the TB model since v3.

A ViT-B/14 that Microsoft trained without labels on 882,775 chest X-rays from MIMIC-CXR, CheXpert,
PadChest, NIH and BRAX (huggingface.co/microsoft/rad-dino, MIT licence). None of this project's TB
sets is in its published training list. Its authors share it "for research purposes only" and say
it is "not meant to be used for clinical practice".

Written in plain torch, so the app needs no extra package. Its output equals that of Hugging Face's
own implementation (largest difference 0.00001).

The TB classifier on top reads the lung part by part. One linear layer gives every part a score, and
the film's score comes from all of them (PartClassifier). It is fitted by scripts/rad_dino_probe.py
from film labels alone. The heatmap the app shows comes from the parts' scores too.
"""
import hashlib
import json
import math
import struct
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

WEIGHTS_URL = ("https://huggingface.co/microsoft/rad-dino/resolve/"
               "110cbc18d5133582e320b43d53bf5c44e410c936/model.safetensors")
WEIGHTS_SHA256 = "dbfb9f54459c38773505de64a6ab7807bdcb392610fe1e697166342e43fb91ae"
WEIGHTS_PATH = Path("data/cache/backbones/rad-dino/model.safetensors")

PATCH = 14  # pixels; one token stands for 14 x 14 of them
PART = 2  # the classifier scores parts of 2 x 2 patches: 10 x 10 parts in a 280-px film
MEAN, STD = 0.5307, 0.2583  # RAD-DINO's own normalisation, for grey values from 0 to 1


def fetch_weights(path=WEIGHTS_PATH) -> Path:
    """Downloads the weights (346 MB) once and checks them against Hugging Face's checksum."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        print(f"Downloading RAD-DINO (346 MB) to {path}")
        urllib.request.urlretrieve(WEIGHTS_URL, part)
        with open(part, "rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != WEIGHTS_SHA256:
            part.unlink()
            raise RuntimeError("The downloaded RAD-DINO weights do not match their checksum")
        part.replace(path)
    return path


def read_safetensors(path) -> dict[str, torch.Tensor]:
    """The float32 tensors of a .safetensors file: an 8-byte length, a JSON header, then raw numbers."""
    raw = np.memmap(path, np.uint8, "r")
    start = 8 + struct.unpack("<Q", raw[:8].tobytes())[0]
    header = json.loads(raw[8:start].tobytes())
    header.pop("__metadata__", None)
    out = {}
    for name, info in header.items():
        if info["dtype"] != "F32":
            raise ValueError(f"{name} is {info['dtype']}, not F32")
        a, b = info["data_offsets"]
        out[name] = torch.from_numpy(np.frombuffer(raw[start + a:start + b].tobytes(), np.float32).copy()).view(info["shape"])
    return out


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.fc1, self.fc2 = nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim)
        self.scale1, self.scale2 = nn.Parameter(torch.ones(dim)), nn.Parameter(torch.ones(dim))

    def forward(self, x):
        n, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.scale1 * self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, d))
        return x + self.scale2 * self.fc2(F.gelu(self.fc1(self.norm2(x))))


class Encoder(nn.Module):
    """Returns every token: the film token (CLS) first, then the patches row by row."""

    def __init__(self, dim: int, depth: int, heads: int, grid: int):
        super().__init__()
        self.grid = grid  # patches per side the position table was trained for
        self.patch = nn.Conv2d(3, dim, PATCH, PATCH)
        self.cls, self.pos = nn.Parameter(torch.zeros(1, 1, dim)), nn.Parameter(torch.zeros(1, 1 + grid * grid, dim))
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def positions(self, h: int, w: int) -> torch.Tensor:
        if h == w == self.grid:
            return self.pos
        table = self.pos[:, 1:].reshape(1, self.grid, self.grid, -1).permute(0, 3, 1, 2)
        table = F.interpolate(table, size=(h, w), mode="bicubic", align_corners=False)
        return torch.cat([self.pos[:, :1], table.permute(0, 2, 3, 1).reshape(1, h * w, -1)], 1)

    def forward(self, x):
        x = self.patch(x)
        h, w = x.shape[-2:]
        x = torch.cat([self.cls.expand(len(x), -1, -1), x.flatten(2).transpose(1, 2)], 1) + self.positions(h, w)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


def part_features(patches: torch.Tensor) -> torch.Tensor:
    """(films, patches, dim) -> (films, parts, dim), row by row: the mean of the patches in each part."""
    side = math.isqrt(patches.shape[1])
    grid = patches.transpose(1, 2).unflatten(2, (side, side))
    return F.avg_pool2d(grid, PART).flatten(2).transpose(1, 2)


def film_features(tokens: torch.Tensor) -> torch.Tensor:
    """The film token next to the mean of the patches: the film as a whole, for the app's other checks."""
    return torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], 1)


class PartClassifier(nn.Module):
    """A TB score for every part of the lung, and one for the film.

    The film's score is the log-mean-exp of its parts: above their mean, below the highest. So disease
    in one corner is not averaged away by the healthy lung around it. `scale` and `shift` turn it into
    the log-odds of TB, and are set on hospitals that the classifier had not seen."""

    def __init__(self, dim: int):
        super().__init__()
        self.part = nn.Linear(dim, 1)
        self.scale, self.shift = nn.Parameter(torch.ones(())), nn.Parameter(torch.zeros(()))

    def part_scores(self, patches: torch.Tensor) -> torch.Tensor:
        """(films, patches, dim) -> (films, rows, columns)"""
        scores = self.part(part_features(patches))[..., 0]
        side = math.isqrt(scores.shape[1])
        return scores.unflatten(1, (side, side))

    def log_odds(self, parts: torch.Tensor) -> torch.Tensor:
        parts = parts.flatten(1)
        return self.scale * (torch.logsumexp(parts, 1) - math.log(parts.shape[1])) + self.shift

    def heat(self, parts: torch.Tensor) -> torch.Tensor:
        """0 to 1 for each part, for the heatmap. The part most like TB gets the strongest colour, the
        others their log-odds of TB next to its own, and parts less likely TB than not get none. The
        whole map fades with the film's own score, so a healthy lung has no hot spot."""
        odds = self.scale * parts + self.shift
        strongest = odds.amax((1, 2), keepdim=True).clamp(min=1e-6)
        return (odds / strongest).clamp(min=0) * torch.sigmoid(self.log_odds(parts)).sqrt()[:, None, None]


class RadDinoClassifier(nn.Module):
    """RAD-DINO with the TB classifier. Takes the same input as the project's other networks (an
    ImageNet-normalised 3-channel film) and gives the same output (a not-TB and a TB logit)."""

    def __init__(self, dim: int = 768, depth: int = 12, heads: int = 12, grid: int = 37):
        super().__init__()
        from src.model import IMAGENET_MEAN, IMAGENET_STD
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.encoder = Encoder(dim, depth, heads, grid)
        self.classifier = PartClassifier(dim)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        gray = (x * self.std + self.mean).mean(dim=1, keepdim=True)
        return self.encoder(((gray - MEAN) / STD).expand(-1, 3, -1, -1))

    def read(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Everything the app needs, in one pass: the log-odds of TB, the score of each part and film_features."""
        tokens = self.tokens(x)
        parts = self.classifier.part_scores(tokens[:, 1:])
        return self.classifier.log_odds(parts), parts, film_features(tokens)

    def forward(self, x):
        tb = self.read(x)[0]
        return torch.stack([torch.zeros_like(tb), tb], 1)


def load_pretrained(model: RadDinoClassifier, path=WEIGHTS_PATH) -> None:
    """Puts the published weights into the encoder; the TB classifier on top stays as it is."""
    theirs = read_safetensors(fetch_weights(path))
    ours = {"patch.weight": theirs["embeddings.patch_embeddings.projection.weight"],
            "patch.bias": theirs["embeddings.patch_embeddings.projection.bias"],
            "cls": theirs["embeddings.cls_token"], "pos": theirs["embeddings.position_embeddings"],
            "norm.weight": theirs["layernorm.weight"], "norm.bias": theirs["layernorm.bias"]}
    names = {"attention.output.dense": "proj", "mlp.fc1": "fc1", "mlp.fc2": "fc2", "norm1": "norm1", "norm2": "norm2"}
    for i in range(len(model.encoder.blocks)):
        a, b = f"encoder.layer.{i}.", f"blocks.{i}."
        for kind in ("weight", "bias"):
            ours[f"{b}qkv.{kind}"] = torch.cat([theirs[f"{a}attention.attention.{n}.{kind}"] for n in ("query", "key", "value")])
            ours.update({f"{b}{o}.{kind}": theirs[f"{a}{t}.{kind}"] for t, o in names.items()})
        ours[f"{b}scale1"], ours[f"{b}scale2"] = theirs[f"{a}layer_scale1.lambda1"], theirs[f"{a}layer_scale2.lambda1"]
    model.encoder.load_state_dict(ours)
