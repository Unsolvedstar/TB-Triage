import json

import numpy as np
import torch
from PIL import Image

import src.infer as infer_mod
from src.infer import load_model_and_config, run_triage


def test_load_model_and_config(tiny_model_dir, monkeypatch):
    monkeypatch.setattr(infer_mod, "CKPT_DIR", tiny_model_dir)

    model, config = load_model_and_config(torch.device("cpu"))

    assert config["architecture"] == "resnet18"
    assert not model.training  # loaded in eval mode


def test_run_triage_returns_expected_keys(tiny_model_dir, make_xray_png, monkeypatch):
    monkeypatch.setattr(infer_mod, "CKPT_DIR", tiny_model_dir)
    model, config = load_model_and_config(torch.device("cpu"))
    image_path = make_xray_png("xray.png", size=128, seed=1)

    result, overlay = run_triage(Image.open(image_path), model, config, torch.device("cpu"))

    assert set(result.keys()) == {"tb_probability", "threshold", "flagged_for_priority_review"}
    assert 0.0 <= result["tb_probability"] <= 1.0
    assert result["threshold"] == config["triage_threshold"]
    assert isinstance(result["flagged_for_priority_review"], bool)
    assert overlay.shape == (224, 224, 3)
    assert overlay.dtype == np.uint8


def test_run_triage_flag_follows_threshold(tiny_model_dir, make_xray_png, monkeypatch):
    monkeypatch.setattr(infer_mod, "CKPT_DIR", tiny_model_dir)
    model, config = load_model_and_config(torch.device("cpu"))
    image_path = make_xray_png("xray.png", size=128, seed=2)

    result, _ = run_triage(Image.open(image_path), model, config, torch.device("cpu"))

    expected_flag = result["tb_probability"] >= config["triage_threshold"]
    assert result["flagged_for_priority_review"] == expected_flag


def test_load_model_and_config_missing_config_raises(tmp_path, monkeypatch):
    empty_dir = tmp_path / "no_models_here"
    empty_dir.mkdir()
    monkeypatch.setattr(infer_mod, "CKPT_DIR", empty_dir)

    try:
        load_model_and_config(torch.device("cpu"))
        assert False, "expected FileNotFoundError"
    except FileNotFoundError as e:
        assert "config" in str(e)


def test_load_model_and_config_missing_checkpoint_raises(tiny_model_dir, monkeypatch):
    (tiny_model_dir / "best_model.pt").unlink()
    monkeypatch.setattr(infer_mod, "CKPT_DIR", tiny_model_dir)

    try:
        load_model_and_config(torch.device("cpu"))
        assert False, "expected FileNotFoundError"
    except FileNotFoundError as e:
        assert "checkpoint" in str(e)
