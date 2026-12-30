"""
A site's own threshold, worked out from its films with a known outcome.

The threshold a model comes with does not suit every hospital. At least 20 confirmed TB films and 20
others from the site itself say what would suit it better. The app only suggests that threshold: a
person has to accept it (backend/main.py).

The rule, measured at five hospitals the model had not seen (README, experiment 12):
  1. Of the site's k TB films, take the r-th lowest score, r = floor((k + 1) * (1 - aim)). The next TB
     film reaches it with a chance of 1 - r / (k + 1), which is at least the aim. The highest threshold
     that finds the aim among the k films themselves, as the app used before, is too high for the next
     ones: aimed at 95%, it found 92%.
  2. Go only half-way there from the model's own threshold for that aim, on the log-odds scale. Which
     films score lowest is partly luck. And where only flagged patients are tested for TB, the ones
     that were missed never show up, so the films ask for too high a threshold.
"""
import math

import numpy as np
from scipy.special import expit, logit

from src.train import sensitivity_at_threshold

AIMS = (0.85, 0.90, 0.95, 0.97)  # the shares of TB that a site can choose from
MIN_PER_CLASS = 20


def tb_films_needed(aim: float) -> int:
    """With fewer, even the lowest score is too high for this aim."""
    return max(MIN_PER_CLASS, math.ceil(1 / (1 - aim) - 1 - 1e-9))


def model_threshold(config: dict, aim: float) -> float:
    """The model's own threshold for this aim, or for the next higher aim that it has one for."""
    own = {float(a): t for a, t in config.get("thresholds", {}).items()} or {1.0: config["triage_threshold"]}
    return own[min((a for a in own if a >= aim - 1e-9), default=max(own))]


def recalibrate_threshold(y_true, y_prob, start: float, target_sensitivity: float = 0.95) -> dict:
    """start: the model's own threshold for this aim (model_threshold)."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if not 0.5 <= target_sensitivity < 1.0:
        raise ValueError("target_sensitivity must be in [0.5, 1.0).")
    n_tb = int((y_true == 1).sum())
    n_normal = int((y_true == 0).sum())
    needed = tb_films_needed(target_sensitivity)
    if n_tb < needed or n_normal < MIN_PER_CLASS:
        raise ValueError(
            f"Finding {target_sensitivity:.0%} of TB needs at least {needed} confirmed TB and {MIN_PER_CLASS} confirmed "
            f"normal films; got {n_tb} TB and {n_normal} normal."
        )

    rank = int((n_tb + 1) * (1 - target_sensitivity) + 1e-9)
    local = np.sort(y_prob[y_true == 1])[rank - 1]
    threshold = float(expit(np.mean(logit(np.clip([start, local], 1e-6, 1 - 1e-6)))))
    sens, spec = sensitivity_at_threshold(y_true, y_prob, threshold)
    return {
        "threshold": threshold,
        "sensitivity": float(sens),
        "specificity": float(spec),
        "n_tb": n_tb,
        "n_normal": n_normal,
    }
