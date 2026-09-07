import numpy as np
import pytest

from src.train import compute_class_weights, find_threshold_for_target_sensitivity, sensitivity_at_threshold


def test_compute_class_weights_upweights_minority_class():
    weights = compute_class_weights({0: 500, 1: 100})
    assert weights == [1.0, 5.0]


def test_compute_class_weights_missing_class_raises():
    with pytest.raises(ValueError):
        compute_class_weights({0: 500})

    with pytest.raises(ValueError):
        compute_class_weights({1: 100})

    with pytest.raises(ValueError):
        compute_class_weights({})


def test_sensitivity_at_threshold_perfect_separation():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])

    sens, spec = sensitivity_at_threshold(y_true, y_prob, threshold=0.5)

    assert sens == 1.0
    assert spec == 1.0


def test_sensitivity_at_threshold_all_flagged():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.9, 0.9, 0.9, 0.9])

    sens, spec = sensitivity_at_threshold(y_true, y_prob, threshold=0.0)

    assert sens == 1.0
    assert spec == 0.0


def test_sensitivity_at_threshold_handles_no_positives():
    y_true = np.array([0, 0, 0, 0])
    y_prob = np.array([0.1, 0.2, 0.3, 0.4])

    sens, spec = sensitivity_at_threshold(y_true, y_prob, threshold=0.5)

    assert sens == 0.0
    assert spec == 1.0


def test_find_threshold_for_target_sensitivity_meets_target():
    rng = np.random.default_rng(0)
    y_true = np.array([0] * 50 + [1] * 50)
    # TB probs skew high, Normal probs skew low, with overlap.
    y_prob = np.concatenate([rng.uniform(0.0, 0.6, 50), rng.uniform(0.3, 1.0, 50)])

    threshold = find_threshold_for_target_sensitivity(y_true, y_prob, target_sensitivity=0.95)
    sens, _ = sensitivity_at_threshold(y_true, y_prob, threshold)

    assert sens >= 0.95


def test_find_threshold_for_target_sensitivity_unreachable_falls_back():
    # No threshold can hit 100% sensitivity except the minimum probability.
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([0.9, 0.1, 0.8, 0.2])

    threshold = find_threshold_for_target_sensitivity(y_true, y_prob, target_sensitivity=1.0)
    sens, _ = sensitivity_at_threshold(y_true, y_prob, threshold)

    assert sens == 1.0


def test_find_threshold_prefers_highest_qualifying_threshold():
    # Two thresholds both hit 100% sensitivity; the tuner should pick the
    # higher one (fewer false positives) rather than an unnecessarily low cutoff.
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.4, 0.6, 0.9])

    threshold = find_threshold_for_target_sensitivity(y_true, y_prob, target_sensitivity=1.0)

    assert threshold >= 0.6
