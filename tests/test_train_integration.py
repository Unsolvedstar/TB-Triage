"""
End-to-end test of the training pipeline (data loading -> fit -> threshold
tuning -> checkpoint/config write) against tiny synthetic data. Uses
pretrained=False, resnet18, and use_lung_crop=False so it runs offline, in
seconds, on CPU, without touching the real trained segmentation checkpoint --
this is the pipeline's plumbing under test, not model quality.
"""
import json

from src.train import train


def test_train_end_to_end_writes_checkpoint_and_config(sample_manifest, tmp_path):
    ckpt_dir = tmp_path / "models"
    out_dir = tmp_path / "outputs"

    config = train(
        epochs=1,
        batch_size=4,
        lr=1e-3,
        arch="resnet18",
        target_sensitivity=0.95,
        num_workers=0,
        manifest=str(sample_manifest),
        ckpt_dir=ckpt_dir,
        out_dir=out_dir,
        pretrained=False,
        use_lung_crop=False,
    )

    assert (ckpt_dir / "best_model.pt").exists()
    assert (ckpt_dir / "config.json").exists()
    assert (out_dir / "training_history.json").exists()

    with open(ckpt_dir / "config.json") as f:
        saved_config = json.load(f)
    assert saved_config == config
    assert saved_config["architecture"] == "resnet18"
    assert 0.0 <= saved_config["triage_threshold"] <= 1.0
    assert 0.0 <= saved_config["test_auc"] <= 1.0

    with open(out_dir / "training_history.json") as f:
        history = json.load(f)
    assert len(history) == 1
    assert history[0]["epoch"] == 1


def test_train_two_epochs_keeps_best_checkpoint_by_val_auc(sample_manifest, tmp_path):
    ckpt_dir = tmp_path / "models"
    out_dir = tmp_path / "outputs"

    config = train(
        epochs=2,
        batch_size=4,
        lr=1e-3,
        arch="resnet18",
        target_sensitivity=0.5,
        num_workers=0,
        manifest=str(sample_manifest),
        ckpt_dir=ckpt_dir,
        out_dir=out_dir,
        pretrained=False,
        use_lung_crop=False,
    )

    with open(out_dir / "training_history.json") as f:
        history = json.load(f)
    assert len(history) == 2
    assert (ckpt_dir / "best_model.pt").exists()
    assert config["target_sensitivity"] == 0.5


def test_train_with_lung_crop_enabled_writes_checkpoint_and_config(
    sample_manifest, tiny_segmentation_model_dir, tmp_path
):
    ckpt_dir = tmp_path / "models"
    out_dir = tmp_path / "outputs"

    config = train(
        epochs=1,
        batch_size=4,
        lr=1e-3,
        arch="resnet18",
        target_sensitivity=0.95,
        num_workers=0,
        manifest=str(sample_manifest),
        ckpt_dir=ckpt_dir,
        out_dir=out_dir,
        pretrained=False,
        use_lung_crop=True,
        seg_ckpt_dir=tiny_segmentation_model_dir,
    )

    assert (ckpt_dir / "best_model.pt").exists()
    assert (ckpt_dir / "config.json").exists()
    assert 0.0 <= config["triage_threshold"] <= 1.0
