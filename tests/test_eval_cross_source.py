import pytest
import torch

from src.eval_cross_source import load_classifier, recalibrate_threshold, run_eval
from src.lung_crop import load_segmentation_model


def test_load_classifier_returns_model_and_config(tiny_model_dir):
    model, config = load_classifier(tiny_model_dir, "best_model.pt", "config.json", torch.device("cpu"))

    assert not model.training
    assert config["architecture"] == "resnet18"


def test_run_eval_returns_expected_keys(sample_manifest, tiny_model_dir):
    model, config = load_classifier(tiny_model_dir, "best_model.pt", "config.json", torch.device("cpu"))

    report = run_eval(str(sample_manifest), model, config, torch.device("cpu"))

    assert report["n"] == 4  # sample_manifest's "test" split: 2 Normal + 2 TB
    assert report["n_normal"] == 2
    assert report["n_tb"] == 2
    assert 0.0 <= report["auc"] <= 1.0
    assert 0.0 <= report["sensitivity_at_0.5"] <= 1.0
    assert 0.0 <= report["specificity_at_0.5"] <= 1.0
    assert report["triage_threshold"] == config["triage_threshold"]


def test_run_eval_reports_confidence_intervals_and_operating_points(sample_manifest, tiny_model_dir):
    model, config = load_classifier(tiny_model_dir, "best_model.pt", "config.json", torch.device("cpu"))

    report = run_eval(str(sample_manifest), model, config, torch.device("cpu"), n_boot=50)

    lo, hi = report["auc_ci95"]
    assert 0.0 <= lo <= hi <= 1.0
    assert set(report["best_case_operating_points"]) == {"sens_90", "sens_95"}
    op = report["best_case_operating_points"]["sens_95"]
    assert op["sensitivity"] >= 0.95
    assert 0.0 <= op["flagged_fraction"] <= 1.0


def test_run_eval_can_disable_bootstrap(sample_manifest, tiny_model_dir):
    model, config = load_classifier(tiny_model_dir, "best_model.pt", "config.json", torch.device("cpu"))

    report = run_eval(str(sample_manifest), model, config, torch.device("cpu"), n_boot=0)

    assert "auc_ci95" not in report


def test_bootstrap_ci_brackets_point_estimate_and_is_deterministic():
    import numpy as np
    from sklearn.metrics import roc_auc_score

    from src.eval_cross_source import bootstrap_ci

    rng = np.random.default_rng(0)
    labels = np.array([0] * 40 + [1] * 40)
    probs = np.clip(labels * 0.3 + rng.normal(0.35, 0.2, 80), 0, 1)

    ci = bootstrap_ci(labels, probs, roc_auc_score, n_boot=200, seed=3)

    assert ci[0] <= roc_auc_score(labels, probs) <= ci[1]
    assert ci == bootstrap_ci(labels, probs, roc_auc_score, n_boot=200, seed=3)


def test_run_eval_works_with_lung_crop_enabled(sample_manifest, tiny_model_dir, tiny_segmentation_model_dir):
    model, config = load_classifier(tiny_model_dir, "best_model.pt", "config.json", torch.device("cpu"))
    seg_model, seg_config = load_segmentation_model(device=torch.device("cpu"), ckpt_dir=tiny_segmentation_model_dir)

    report = run_eval(
        str(sample_manifest), model, config, torch.device("cpu"),
        seg_model=seg_model, seg_config=seg_config,
    )

    assert report["n"] == 4
    assert 0.0 <= report["auc"] <= 1.0


def test_run_eval_rejects_single_class_manifest(sample_manifest, tiny_model_dir, tmp_path):
    import pandas as pd

    model, config = load_classifier(tiny_model_dir, "best_model.pt", "config.json", torch.device("cpu"))

    df = pd.read_csv(sample_manifest)
    single_class = df[(df["split"] == "test") & (df["label"] == 0)]
    single_class_path = tmp_path / "single_class_manifest.csv"
    single_class.to_csv(single_class_path, index=False)

    with pytest.raises(ValueError):
        run_eval(str(single_class_path), model, config, torch.device("cpu"))


def test_recalibrate_threshold_returns_expected_keys(sample_manifest, tiny_model_dir):
    model, config = load_classifier(tiny_model_dir, "best_model.pt", "config.json", torch.device("cpu"))

    report = recalibrate_threshold(str(sample_manifest), model, config, torch.device("cpu"), calibration_frac=0.5)

    assert report["n_calibration"] + report["n_test"] == 4  # sample_manifest's "test" split
    assert report["original_threshold"] == config["triage_threshold"]
    assert 0.0 <= report["original_sensitivity_on_test"] <= 1.0
    assert 0.0 <= report["recalibrated_sensitivity_on_test"] <= 1.0
    assert 0.0 <= report["recalibrated_threshold"] <= 1.0


def test_recalibrate_threshold_is_deterministic_given_seed(sample_manifest, tiny_model_dir):
    model, config = load_classifier(tiny_model_dir, "best_model.pt", "config.json", torch.device("cpu"))

    first = recalibrate_threshold(str(sample_manifest), model, config, torch.device("cpu"), seed=1)
    second = recalibrate_threshold(str(sample_manifest), model, config, torch.device("cpu"), seed=1)

    assert first == second
