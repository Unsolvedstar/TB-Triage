import numpy as np
import pytest
import torch

from src.model import build_model
from src.ood import extract_features, fit_ood, load_stats, mahalanobis, ood_score, save_stats


def _blob(n, shift=0.0, seed=0, d=16):
    return np.random.default_rng(seed).normal(shift, 1.0, size=(n, d))


def test_in_distribution_mostly_not_flagged_and_far_points_flagged():
    stats = fit_ood(_blob(400, seed=0), _blob(300, seed=1), percentile=99)
    inside = mahalanobis(_blob(300, seed=2), stats)
    outside = mahalanobis(_blob(50, shift=6.0, seed=3), stats)
    thr = float(stats["threshold"])
    assert (inside > thr).mean() < 0.05
    assert (outside > thr).mean() > 0.95


def test_save_load_roundtrip(tmp_path):
    stats = fit_ood(_blob(100), _blob(60, seed=1))
    save_stats(stats, tmp_path / "s.npz")
    loaded = load_stats(tmp_path / "s.npz")
    assert ood_score(_blob(1, seed=5), loaded) == ood_score(_blob(1, seed=5), stats)
    assert load_stats(tmp_path / "missing.npz") is None


def test_fit_needs_enough_samples():
    with pytest.raises(ValueError):
        fit_ood(_blob(5), _blob(5))


@pytest.mark.parametrize("arch,dim", [("resnet18", 512)])
def test_extract_features_shape(arch, dim):
    model = build_model(arch, pretrained=False).eval()
    with torch.no_grad():
        feats = extract_features(model, arch, torch.zeros(2, 3, 64, 64))
    assert feats.shape == (2, dim)
