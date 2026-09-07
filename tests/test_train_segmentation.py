import json

import torch

from src.train_segmentation import combined_loss, dice_coefficient, dice_loss, train


def test_dice_coefficient_perfect_match_is_one():
    logits = torch.full((1, 1, 4, 4), 10.0)  # sigmoid(10) ~= 1.0
    targets = torch.ones((1, 1, 4, 4))
    assert dice_coefficient(logits, targets) == 1.0


def test_dice_coefficient_no_overlap_is_near_zero():
    logits = torch.full((1, 1, 4, 4), 10.0)
    targets = torch.zeros((1, 1, 4, 4))
    assert dice_coefficient(logits, targets) < 1e-5


def test_dice_coefficient_empty_target_and_prediction_is_one():
    # Both empty (no lung pixels predicted or present) should count as a perfect
    # match, not an undefined 0/0 -- the eps smoothing handles this.
    logits = torch.full((1, 1, 4, 4), -10.0)
    targets = torch.zeros((1, 1, 4, 4))
    assert dice_coefficient(logits, targets) == 1.0


def test_dice_loss_decreases_as_predictions_improve():
    targets = torch.ones((1, 1, 4, 4))
    bad_logits = torch.full((1, 1, 4, 4), -10.0)
    good_logits = torch.full((1, 1, 4, 4), 10.0)
    assert dice_loss(good_logits, targets).item() < dice_loss(bad_logits, targets).item()


def test_combined_loss_is_finite_and_nonnegative():
    logits = torch.randn(2, 1, 8, 8)
    targets = (torch.rand(2, 1, 8, 8) > 0.5).float()
    loss = combined_loss(logits, targets)
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0


def test_train_end_to_end_writes_checkpoint_and_config(sample_segmentation_manifest, tmp_path):
    ckpt_dir = tmp_path / "models"
    out_dir = tmp_path / "outputs"

    config = train(
        epochs=1,
        batch_size=2,
        lr=1e-3,
        base_channels=4,
        num_workers=0,
        manifest=str(sample_segmentation_manifest),
        ckpt_dir=ckpt_dir,
        out_dir=out_dir,
    )

    assert (ckpt_dir / "segmentation_model.pt").exists()
    assert (ckpt_dir / "segmentation_config.json").exists()
    assert (out_dir / "segmentation_training_history.json").exists()

    with open(ckpt_dir / "segmentation_config.json") as f:
        saved_config = json.load(f)
    assert saved_config == config
    assert 0.0 <= saved_config["val_dice"] <= 1.0

    with open(out_dir / "segmentation_training_history.json") as f:
        history = json.load(f)
    assert len(history) == 1
