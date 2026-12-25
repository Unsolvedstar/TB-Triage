"""
Evaluates the trained TB classifier on a held-out set drawn from a source
NOT present in its training data -- the direct test of whether it
generalizes past the source-artifact shortcut documented in the README,
which same-source-mixed train/val/test splits can't reveal.

Also supports threshold recalibration (--recalibrate): the Montgomery check
showed AUC survives cross-source reasonably well (~0.72-0.77, well above
chance) while sensitivity at the *validation-tuned* threshold collapses to
1.7-3.4% -- i.e. ranking partially transfers but the specific probability
cutoff doesn't. --recalibrate quantifies how much of that collapse is fixed
by simply re-tuning the threshold on a small labeled sample from the new
site, versus the underlying ranking problem that recalibration can't touch.

Usage:
    python -m src.eval_cross_source --manifest data/processed/montgomery_eval_manifest.csv
    python -m src.eval_cross_source --manifest ... --no-lung-crop
    python -m src.eval_cross_source --manifest ... \\
        --best-model-name best_model_pre_lungcrop.pt --config-name config_pre_lungcrop.json
    python -m src.eval_cross_source --manifest ... --recalibrate --calibration-frac 0.5
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from src.dataset import FilmFormat, TBChestXrayDataset, film_format
from src.lung_crop import load_segmentation_model
from src.model import build_model
from src.train import evaluate, find_threshold_for_target_sensitivity, sensitivity_at_threshold

CKPT_DIR = Path("models")


def load_classifier(ckpt_dir: Path, best_model_name: str, config_name: str, device):
    with open(ckpt_dir / config_name) as f:
        config = json.load(f)
    model = build_model(config["architecture"], pretrained=False)
    model.load_state_dict(torch.load(ckpt_dir / best_model_name, map_location=device, weights_only=True))
    model.to(device).eval()
    return model, config


def score_manifest(manifest, model, device, seg_model=None, seg_config=None, batch_size=16, num_workers=0,
                   fmt: FilmFormat = FilmFormat()):
    """Scores every image in manifest's "test" split once. Returns (labels, probs)."""
    ds = TBChestXrayDataset(manifest, split="test", seg_model=seg_model, seg_config=seg_config, device=device, fmt=fmt)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    labels, probs = evaluate(model, loader, device)
    if len(set(labels.tolist())) < 2:
        raise ValueError("Held-out set must contain both classes to evaluate.")
    return labels, probs


def bootstrap_ci(labels, probs, metric_fn, n_boot=1000, seed=42, alpha=0.05):
    """Stratified bootstrap percentile CI for metric_fn(labels, probs).

    Positives and negatives are resampled separately so every replicate keeps
    both classes (AUC is undefined otherwise). With only ~58 TB cases in the
    Montgomery holdout, the intervals are wide -- which is the point: they show
    which model-vs-model differences are real and which are noise.
    """
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(labels == 1)
    neg_idx = np.flatnonzero(labels == 0)
    stats = []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        stats.append(metric_fn(labels[idx], probs[idx]))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _operating_point(labels, probs, target_sensitivity):
    """Specificity and flagged fraction at the threshold that just reaches
    target_sensitivity on this same data. Optimistic (threshold is tuned on
    the evaluated set) -- it's the best-case triage queue for this ranking."""
    thr = find_threshold_for_target_sensitivity(labels, probs, target_sensitivity)
    sens, spec = sensitivity_at_threshold(labels, probs, thr)
    return {
        "threshold": float(thr),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "flagged_fraction": float((probs >= thr).mean()),
    }


def run_eval(
    manifest, model, config, device, seg_model=None, seg_config=None, batch_size=16, num_workers=0,
    n_boot=1000,
):
    labels, probs = score_manifest(
        manifest, model, device, seg_model=seg_model, seg_config=seg_config,
        batch_size=batch_size, num_workers=num_workers, fmt=film_format(config["architecture"]),
    )

    auc = roc_auc_score(labels, probs)
    sens_05, spec_05 = sensitivity_at_threshold(labels, probs, 0.5)
    sens_tuned, spec_tuned = sensitivity_at_threshold(labels, probs, config["triage_threshold"])

    report = {
        "n": len(labels),
        "n_normal": int((labels == 0).sum()),
        "n_tb": int((labels == 1).sum()),
        "auc": float(auc),
        "sensitivity_at_0.5": float(sens_05),
        "specificity_at_0.5": float(spec_05),
        "triage_threshold": config["triage_threshold"],
        "sensitivity_at_triage_threshold": float(sens_tuned),
        "specificity_at_triage_threshold": float(spec_tuned),
        "best_case_operating_points": {
            f"sens_{int(t * 100)}": _operating_point(labels, probs, t) for t in (0.90, 0.95)
        },
    }
    if n_boot:
        report["auc_ci95"] = bootstrap_ci(labels, probs, roc_auc_score, n_boot=n_boot)
        report["sensitivity_at_triage_threshold_ci95"] = bootstrap_ci(
            labels, probs,
            lambda l, p: sensitivity_at_threshold(l, p, config["triage_threshold"])[0],
            n_boot=n_boot,
        )
    return report


def recalibrate_threshold(
    manifest, model, config, device, seg_model=None, seg_config=None,
    calibration_frac=0.5, target_sensitivity=None, seed=42, batch_size=16, num_workers=0,
):
    """Splits the held-out manifest into a calibration subset and a test subset
    (stratified by label), scores every image once, tunes a threshold for
    target_sensitivity on the calibration subset only, and reports metrics on
    the test subset for both the ORIGINAL (validation-transferred) threshold
    and the RECALIBRATED (domain-appropriate) one -- so the gap between them
    shows how much of a cross-source sensitivity collapse is a
    threshold-transfer problem versus an underlying ranking problem (which
    recalibration can't fix, since it never touches the model's features).
    """
    labels, probs = score_manifest(
        manifest, model, device, seg_model=seg_model, seg_config=seg_config,
        batch_size=batch_size, num_workers=num_workers, fmt=film_format(config["architecture"]),
    )
    target_sensitivity = target_sensitivity if target_sensitivity is not None else config["target_sensitivity"]

    calib_idx, test_idx = train_test_split(
        np.arange(len(labels)), test_size=1 - calibration_frac, stratify=labels, random_state=seed
    )
    calib_labels, calib_probs = labels[calib_idx], probs[calib_idx]
    test_labels, test_probs = labels[test_idx], probs[test_idx]

    recalibrated_threshold = find_threshold_for_target_sensitivity(calib_labels, calib_probs, target_sensitivity)

    original_sens, original_spec = sensitivity_at_threshold(test_labels, test_probs, config["triage_threshold"])
    recalib_sens, recalib_spec = sensitivity_at_threshold(test_labels, test_probs, recalibrated_threshold)

    return {
        "n_calibration": len(calib_idx),
        "n_test": len(test_idx),
        "target_sensitivity": target_sensitivity,
        "original_threshold": config["triage_threshold"],
        "original_sensitivity_on_test": float(original_sens),
        "original_specificity_on_test": float(original_spec),
        "recalibrated_threshold": float(recalibrated_threshold),
        "recalibrated_sensitivity_on_test": float(recalib_sens),
        "recalibrated_specificity_on_test": float(recalib_spec),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="Held-out manifest CSV (filepath,label,split)")
    parser.add_argument("--ckpt-dir", default=str(CKPT_DIR))
    parser.add_argument("--best-model-name", default="best_model.pt")
    parser.add_argument("--config-name", default="config.json")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-lung-crop", dest="use_lung_crop", action="store_false")
    parser.set_defaults(use_lung_crop=True)
    parser.add_argument(
        "--recalibrate", action="store_true",
        help="Also report sensitivity/specificity with the threshold re-tuned on a "
             "calibration split of the held-out manifest itself, vs. the original threshold.",
    )
    parser.add_argument("--calibration-frac", type=float, default=0.5)
    parser.add_argument(
        "--n-boot", type=int, default=1000,
        help="Bootstrap replicates for 95%% confidence intervals (0 disables).",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.ckpt_dir)
    model, config = load_classifier(ckpt_dir, args.best_model_name, args.config_name, device)

    seg_model, seg_config = None, None
    if args.use_lung_crop:
        seg_model, seg_config = load_segmentation_model(device=device)

    report = run_eval(
        args.manifest, model, config, device,
        seg_model=seg_model, seg_config=seg_config,
        batch_size=args.batch_size, num_workers=args.num_workers, n_boot=args.n_boot,
    )
    print(json.dumps(report, indent=2))

    if args.recalibrate:
        recalib_report = recalibrate_threshold(
            args.manifest, model, config, device,
            seg_model=seg_model, seg_config=seg_config,
            calibration_frac=args.calibration_frac,
            batch_size=args.batch_size, num_workers=args.num_workers,
        )
        print("\n--- Threshold recalibration ---")
        print(json.dumps(recalib_report, indent=2))


if __name__ == "__main__":
    main()
