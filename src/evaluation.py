"""
One evaluation report shape for every candidate model, so the training
scripts, the model card the app displays, and the README all quote the same
numbers computed the same way.
"""
import numpy as np
from sklearn.metrics import roc_auc_score

from src.eval_cross_source import _operating_point, bootstrap_ci
from src.train import sensitivity_at_threshold


def score_report(labels, probs, threshold: float, n_boot: int = 1000, subgroups=None) -> dict:
    """AUC with 95% CI, sensitivity/specificity (with CIs) at `threshold`,
    best-case operating points at 90/95% sensitivity, and, when `subgroups`
    is given, the flag rate within each subgroup (e.g. healthy vs sick-but-not-TB)."""
    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=float)
    sens, spec = sensitivity_at_threshold(labels, probs, threshold)
    report = {
        "n": int(len(labels)),
        "n_tb": int(labels.sum()),
        "n_not_tb": int((labels == 0).sum()),
        "threshold": float(threshold),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "flagged_fraction": float((probs >= threshold).mean()),
    }
    if labels.min() == labels.max():
        return report
    report["auc"] = float(roc_auc_score(labels, probs))
    report["operating_points"] = {
        f"sens_{int(t * 100)}": _operating_point(labels, probs, t) for t in (0.90, 0.95)
    }
    if n_boot:
        report["auc_ci95"] = bootstrap_ci(labels, probs, roc_auc_score, n_boot=n_boot)
        report["sensitivity_ci95"] = bootstrap_ci(
            labels, probs, lambda l, p: sensitivity_at_threshold(l, p, threshold)[0], n_boot=n_boot)
        report["specificity_ci95"] = bootstrap_ci(
            labels, probs, lambda l, p: sensitivity_at_threshold(l, p, threshold)[1], n_boot=n_boot)
    if subgroups is not None:
        subgroups = np.asarray(subgroups)
        report["flag_rate_by_subgroup"] = {
            str(g): {"n": int((subgroups == g).sum()), "flag_rate": float((probs[subgroups == g] >= threshold).mean())}
            for g in sorted(set(subgroups.tolist()))
        }
    return report


def auc_within_sources(labels, probs, sources, n_boot: int = 1000) -> dict:
    """AUC (95% CI) inside each source that has both classes.

    Pooled AUC across sources rewards telling hospitals apart whenever the TB
    share differs between them. Within one source, scanner and processing are
    shared by both classes, so this is the cleaner measure of disease detection.
    """
    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=float)
    sources = np.asarray(sources)
    out = {}
    for src in sorted(set(sources)):
        m = sources == src
        if labels[m].min() == labels[m].max():
            continue
        lo, hi = bootstrap_ci(labels[m], probs[m], roc_auc_score, n_boot=n_boot)
        out[str(src)] = {"n": int(m.sum()), "n_tb": int(labels[m].sum()),
                         "auc": float(roc_auc_score(labels[m], probs[m])), "auc_ci95": [float(lo), float(hi)]}
    return out


def summary_line(name: str, r: dict) -> str:
    ci = r.get("auc_ci95")
    auc = f"AUC {r['auc']:.3f}" + (f" ({ci[0]:.3f}-{ci[1]:.3f})" if ci else "") if "auc" in r else "AUC n/a"
    return (f"{name:<22} n={r['n']:<5} {auc}  sens {r['sensitivity']:.3f}  spec {r['specificity']:.3f}"
            f"  flagged {r['flagged_fraction']:.2f}")
