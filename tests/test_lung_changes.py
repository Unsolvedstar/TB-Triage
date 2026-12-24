import numpy as np
import pytest
import torch

import src.infer as infer_mod
from src.infer import analyze_image, load_model_and_config
from src.lung_changes import changes_score, has_lung_changes, load_check, network_id, save_check
from src.model import build_model


@pytest.fixture
def model():
    torch.manual_seed(0)
    return build_model("resnet18", pretrained=False).eval()


def test_label_starts_at_the_cut_off():
    check = {"weights": np.array([2.0, 0.0]), "intercept": -1.0, "cut_off": 0.5}
    films = np.array([[0.4, 9.0], [0.5, 9.0], [0.6, 9.0]], dtype=np.float32)
    assert changes_score(films, check) == pytest.approx([1 / (1 + np.exp(0.2)), 0.5, 1 / (1 + np.exp(-0.2))])
    assert [has_lung_changes(f[None], check) for f in films] == [False, True, True]
    with np.errstate(all="raise"):  # images that are nothing like a film can give huge scores
        assert changes_score(films * 1e6, check) == pytest.approx(1)


def test_check_is_only_used_with_the_network_it_was_made_for(model, tmp_path, caplog):
    path = tmp_path / "lung_changes.json"
    assert load_check(model, path) is None and not caplog.records  # no check: nothing to report

    weights = np.random.default_rng(0).normal(size=512)
    save_check({"network": network_id(model), "weights": weights, "intercept": np.float64(0.1), "cut_off": 0.3, "tb_model": "v2.1 \u00b7 test"}, path)
    check = load_check(model, path)
    assert np.array_equal(check["weights"], weights) and check["intercept"] == 0.1 and check["tb_model"] == "v2.1 \u00b7 test"

    with torch.no_grad():
        model.fc.weight += 1  # another TB classifier on the same network: the features are the same
    assert load_check(model, path)
    with torch.no_grad():
        model.conv1.weight += 1e-3
    assert load_check(model, path) is None and "another network" in caplog.text


def test_analysis_adds_the_answer_and_changes_nothing_else(tiny_model_dir, make_xray_png, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(infer_mod, "CKPT_DIR", tiny_model_dir)
    model, config = load_model_and_config(torch.device("cpu"))
    film = Image.open(make_xray_png("a.png", size=128, seed=1))
    ood = {"mean": np.zeros(512), "precision": np.eye(512), "threshold": np.float64(1e9)}
    check = {"weights": np.zeros(512), "intercept": 1.0, "cut_off": 0.5}

    plain = analyze_image(film, model, config, torch.device("cpu"), ood_stats=ood)
    both = analyze_image(film, model, config, torch.device("cpu"), ood_stats=ood, lung_check=check)
    assert both.pop("lung_changes") is True and both.keys() == plain.keys()
    assert all(np.array_equal(both[k], plain[k]) for k in plain)
    assert analyze_image(film, model, config, torch.device("cpu"), lung_check={**check, "intercept": -1.0})["lung_changes"] is False
