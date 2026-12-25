"""
Feature-space out-of-distribution (OOD) detection.

Fits a Gaussian to the classifier's penultimate-layer features on in-distribution
films and scores new films by Mahalanobis distance. A film far from anything the
model saw in training gets an "unfamiliar image" warning, so a reviewer knows the
TB score is extrapolating. Complements src/quality.py, which only catches
obvious problems (colour photos, tiny or blank images).

Limits: this flags images unlike the *training sources*. A different but perfectly
good hospital scanner can trip it, which is the point -- the score there is less
trustworthy -- but it is not a proof of error, and an in-distribution flag is not
a proof of correctness.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf

from src.model import DENSENET_ARCHS

OOD_STATS_PATH = Path("models/ood_stats.npz")
DEFAULT_PERCENTILE = 99.0


def extract_features(model, architecture: str, input_tensor: torch.Tensor) -> torch.Tensor:
    """Globally pooled penultimate features, shape (N, D), without the classifier head."""
    if architecture in DENSENET_ARCHS:
        x = F.relu(model.features(input_tensor))
        return F.adaptive_avg_pool2d(x, 1).flatten(1)
    if architecture == "rad_dino":
        return model.read(input_tensor)[2]
    if architecture == "resnet18":
        body = torch.nn.Sequential(*list(model.children())[:-1])
        return body(input_tensor).flatten(1)
    raise ValueError(f"Unknown architecture: {architecture}")


def fit_ood(train_features: np.ndarray, calib_features: np.ndarray,
            percentile: float = DEFAULT_PERCENTILE) -> dict:
    """Gaussian fit on train_features; threshold = `percentile` of distances on held-out calib_features."""
    train_features = np.asarray(train_features, dtype=np.float64)
    if len(train_features) < 20:
        raise ValueError("Need at least 20 in-distribution samples to fit an OOD detector.")
    lw = LedoitWolf().fit(train_features)
    stats = {"mean": lw.location_, "precision": lw.precision_}
    calib = mahalanobis(np.asarray(calib_features, dtype=np.float64), stats)
    stats["threshold"] = np.float64(np.percentile(calib, percentile))
    stats["percentile"] = np.float64(percentile)
    return stats


def mahalanobis(features: np.ndarray, stats: dict) -> np.ndarray:
    diff = np.atleast_2d(features) - stats["mean"]
    return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", diff, stats["precision"], diff), 0.0))


def save_stats(stats: dict, path=OOD_STATS_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: np.asarray(v) for k, v in stats.items()})


def load_stats(path=OOD_STATS_PATH) -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def ood_score(feature: np.ndarray, stats: dict) -> dict:
    """Distance and whether it exceeds the calibrated threshold."""
    d = float(mahalanobis(feature, stats)[0])
    return {"ood_distance": d, "unfamiliar": d > float(stats["threshold"])}


def summarize(distances: np.ndarray, stats: dict) -> dict:
    """Fraction of a set of films that would be flagged unfamiliar (for evaluation reports)."""
    thr = float(stats["threshold"])
    return {"n": int(len(distances)), "flagged_fraction": float((np.asarray(distances) > thr).mean()),
            "median_distance": float(np.median(distances))}


if __name__ == "__main__":
    print(json.dumps({"hint": "Fit with: python scripts/fit_ood.py"}))
