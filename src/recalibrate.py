"""
Per-site threshold recalibration.

Cross-source evaluation showed the validation-tuned threshold does not
transfer between sites (sensitivity collapsed on Montgomery, over-flagged on
the Pakistan set). A site can fix this by scoring a small batch of its own
confirmed cases and re-tuning the threshold to its target sensitivity.
"""
import numpy as np

from src.train import find_threshold_for_target_sensitivity, sensitivity_at_threshold

MIN_PER_CLASS = 20


def recalibrate_threshold(y_true, y_prob, target_sensitivity: float = 0.95,
                          min_per_class: int = MIN_PER_CLASS) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n_tb = int((y_true == 1).sum())
    n_normal = int((y_true == 0).sum())
    if n_tb < min_per_class or n_normal < min_per_class:
        raise ValueError(
            f"Need at least {min_per_class} confirmed TB and {min_per_class} confirmed normal "
            f"films to recalibrate; got {n_tb} TB and {n_normal} normal."
        )
    if not 0.5 <= target_sensitivity < 1.0:
        raise ValueError("target_sensitivity must be in [0.5, 1.0).")

    threshold = find_threshold_for_target_sensitivity(y_true, y_prob, target_sensitivity)
    sens, spec = sensitivity_at_threshold(y_true, y_prob, threshold)
    return {
        "threshold": threshold,
        "sensitivity": float(sens),
        "specificity": float(spec),
        "n_tb": n_tb,
        "n_normal": n_normal,
    }
