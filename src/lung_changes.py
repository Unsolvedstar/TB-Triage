"""
Second check beside the TB model: does the film show lung changes, or look healthy?

A logistic regression on the image features that the TB model already uses. It learned "any lung
disease, TB included" against "healthy" (scripts/research/lung_changes_check.py --save). The app
shows its label only on films that are not flagged as TB, and it never changes a TB score or flag.

Limits: it cannot tell which disease a film shows, and a film without the label is not
necessarily healthy. Its results per hospital are in the README (research, experiment 9).
"""
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
from scipy.special import expit

CHECK_PATH = Path("models/lung_changes.json")
log = logging.getLogger("triage")


def network_id(model) -> str:
    """Identifies the network that makes the features. The TB classifier on top is left out:
    refitting only that, as v2.1 did, leaves the features and so this check unchanged."""
    digest = hashlib.sha1()
    for name, values in model.state_dict().items():
        if not name.startswith(("classifier.", "fc.")):
            digest.update(name.encode() + values.cpu().numpy().tobytes())
    return digest.hexdigest()


def save_check(check: dict, path=CHECK_PATH) -> None:
    """check: network (network_id), weights, intercept, cut_off, and anything the app should say about it."""
    Path(path).write_text(json.dumps({**check, "weights": list(check["weights"])}, indent=1), encoding="utf-8")


def load_check(model, path=CHECK_PATH) -> dict | None:
    """The check for this model, or None if there is none. On another network's features the weights
    would give meaningless labels, so a check that was made for one is not used."""
    if not Path(path).exists():
        return None
    check = json.loads(Path(path).read_text(encoding="utf-8"))
    if check["network"] != network_id(model):
        log.warning("%s was made for another network, so the app shows no lung-changes labels", path)
        return None
    return {**check, "weights": np.array(check["weights"])}


def changes_score(features: np.ndarray, check: dict) -> np.ndarray:
    """One score per film (row), 0 to 1: how much it looks like a film with lung disease."""
    return expit(np.asarray(features, dtype=np.float64) @ check["weights"] + check["intercept"])


def has_lung_changes(features: np.ndarray, check: dict) -> bool:
    """The answer for a single film."""
    return bool(changes_score(features, check)[0] >= check["cut_off"])
