import json
import struct

import numpy as np
import pytest
import torch
from PIL import Image

import src.rad_dino as rad_dino
from src.dataset import build_transforms, film_format, preprocess_with_box
from src.gradcam import compute_cam
from src.infer import analyze_image
from src.ood import extract_features
from src.preprocess_cache import build_cache, cache_path
from src.rad_dino import PartClassifier, RadDinoClassifier, load_pretrained, read_safetensors

FMT = film_format("rad_dino")


@pytest.fixture
def tiny():
    torch.manual_seed(0)
    model = RadDinoClassifier(dim=24, depth=2, heads=2, grid=5).eval()
    for p in model.encoder.parameters():
        torch.nn.init.normal_(p, std=0.1)
    return model


def test_output_is_a_two_class_logit_at_any_input_size(tiny):
    x = torch.randn(2, 3, FMT.size, FMT.size)
    with torch.no_grad():
        out = tiny(x)
        log_odds, parts, features = tiny.read(x)
    assert out.shape == (2, 2) and parts.shape == (2, 10, 10) and features.shape == (2, 48)
    assert torch.allclose(torch.softmax(out, 1)[:, 1], torch.sigmoid(log_odds))
    assert torch.equal(extract_features(tiny, "rad_dino", x), features)
    assert tiny.encoder.positions(5, 5) is tiny.encoder.pos  # its own size: nothing to resize


def test_film_score_lies_between_the_mean_and_the_highest_part():
    clf = PartClassifier(4)
    healthy, one_sick = torch.full((1, 10, 10), -3.0), torch.full((1, 10, 10), -3.0)
    one_sick[0, 2, 7] = 6.0
    with torch.no_grad():
        assert clf.log_odds(healthy).item() == pytest.approx(-3)
        assert one_sick.mean() < clf.log_odds(one_sick).item() < one_sick.max()
        clf.scale.fill_(2)
        clf.shift.fill_(-1)
        assert clf.log_odds(healthy).item() == pytest.approx(-7)


def test_heat_is_strongest_where_the_lung_looks_most_like_tb_and_fades_with_the_film_score():
    clf = PartClassifier(4)
    parts = torch.full((2, 10, 10), -8.0)
    parts[0, 2, 7], parts[0, 5, 5], parts[0, 5, 6] = 4.0, 2.0, -1.0
    with torch.no_grad():
        heat, nothing = clf.heat(parts)
        film = torch.sigmoid(clf.log_odds(parts))[0].item()
    assert heat.max() == heat[2, 7] and heat[2, 7].item() == pytest.approx(film ** 0.5)
    assert heat[5, 5].item() == pytest.approx(film ** 0.5 / 2) and heat[5, 6] == 0
    assert nothing.max() == 0  # no part looks more like TB than not


def test_parts_are_blocks_of_two_by_two_patches_in_place():
    clf = PartClassifier(1)
    with torch.no_grad():
        clf.part.weight.fill_(1)
        clf.part.bias.fill_(0)
        patches = torch.arange(16.0).view(1, 16, 1)  # a 4 x 4 grid, row by row
        assert clf.part_scores(patches)[0].tolist() == [[2.5, 4.5], [10.5, 12.5]]


def test_heatmap_of_a_healthy_film_has_no_hot_spot(tiny):
    x = torch.randn(1, 3, FMT.size, FMT.size)
    with torch.no_grad():
        tiny.classifier.part.weight.fill_(0)
        tiny.classifier.part.bias.fill_(-6)
    assert compute_cam(tiny, "rad_dino", x).max() == 0
    with torch.no_grad():
        tiny.classifier.part.bias.fill_(6)
    cam = compute_cam(tiny, "rad_dino", x)
    assert cam.shape == (FMT.size, FMT.size) and cam.min() > 0.99


def test_film_keeps_its_own_contrast(make_xray_png):
    film = Image.open(make_xray_png("a.png", size=300, seed=3)).convert("RGB")
    assert build_transforms(train=False, fmt=FMT)(film).shape == (3, 280, 280)
    inside = np.asarray(film.convert("L"))[18:-18, 18:-18]
    assert np.array_equal(np.asarray(preprocess_with_box(film, clahe=False)[0].convert("L")), inside)
    assert not np.array_equal(np.asarray(preprocess_with_box(film)[0].convert("L")), inside)


@pytest.mark.parametrize("size", [300, 900])
def test_uploaded_film_gets_the_pixels_of_a_training_film(make_xray_png, tmp_path, size):
    path = str(make_xray_png("a.png", size=size, seed=5))
    assert build_cache([path], tmp_path / "cache", workers=1, use_lung_crop=False, fmt=FMT)["errors"] == []
    stored = Image.open(cache_path(path, tmp_path / "cache"))
    assert stored.size == (518, 518)
    uploaded = build_transforms(train=False, fmt=FMT)(Image.open(path).convert("RGB"))
    trained_on = build_transforms(train=False, cached=True, fmt=FMT)(stored.convert("RGB"))
    assert torch.equal(uploaded, trained_on)


def test_app_analysis_agrees_with_the_model(tiny, make_xray_png):
    film = Image.open(make_xray_png("a.png", size=400, seed=1))
    ood = {"mean": np.zeros(48), "precision": np.eye(48), "threshold": np.float64(1e9)}
    result = analyze_image(film, tiny, {"architecture": "rad_dino"}, torch.device("cpu"), ood_stats=ood)
    x = build_transforms(train=False, fmt=FMT)(film.convert("RGB"))[None]
    with torch.no_grad():
        assert result["tb_probability"] == pytest.approx(torch.softmax(tiny(x), 1)[0, 1].item(), abs=1e-6)
    assert result["cam"].shape == result["model_input"].shape == (280, 280)
    assert result["box"] == (24, 24, 376, 376) and result["unfamiliar"] is False


def _write_safetensors(path, tensors):
    header, raw = {}, b""
    for name, t in tensors.items():
        data = t.numpy().astype("<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(t.shape), "data_offsets": [len(raw), len(raw) + len(data)]}
        raw += data
    text = json.dumps({"__metadata__": {"format": "pt"}, **header}).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + raw)


def test_published_weights_end_up_in_the_right_places(tiny, tmp_path):
    torch.manual_seed(1)
    d, theirs = 24, {}
    theirs["embeddings.patch_embeddings.projection.weight"] = torch.randn(d, 3, 14, 14)
    theirs["embeddings.patch_embeddings.projection.bias"] = torch.randn(d)
    theirs["embeddings.cls_token"], theirs["embeddings.position_embeddings"] = torch.randn(1, 1, d), torch.randn(1, 26, d)
    theirs["layernorm.weight"], theirs["layernorm.bias"] = torch.randn(d), torch.randn(d)
    for i in range(2):
        a = f"encoder.layer.{i}."
        for name, (n, m) in {"attention.attention.query": (d, d), "attention.attention.key": (d, d),
                             "attention.attention.value": (d, d), "attention.output.dense": (d, d),
                             "mlp.fc1": (4 * d, d), "mlp.fc2": (d, 4 * d)}.items():
            theirs[f"{a}{name}.weight"], theirs[f"{a}{name}.bias"] = torch.randn(n, m), torch.randn(n)
        for name in ("norm1", "norm2"):
            theirs[f"{a}{name}.weight"], theirs[f"{a}{name}.bias"] = torch.randn(d), torch.randn(d)
        theirs[f"{a}layer_scale1.lambda1"], theirs[f"{a}layer_scale2.lambda1"] = torch.randn(d), torch.randn(d)
    path = tmp_path / "model.safetensors"
    _write_safetensors(path, theirs)
    assert all(torch.equal(v, theirs[k]) for k, v in read_safetensors(path).items())

    before = tiny.classifier.part.weight.clone()
    load_pretrained(tiny, path)
    block = tiny.encoder.blocks[1]
    q, k, v = block.qkv.weight.chunk(3)
    assert torch.equal(q, theirs["encoder.layer.1.attention.attention.query.weight"])
    assert torch.equal(k, theirs["encoder.layer.1.attention.attention.key.weight"])
    assert torch.equal(v, theirs["encoder.layer.1.attention.attention.value.weight"])
    assert torch.equal(block.fc2.bias, theirs["encoder.layer.1.mlp.fc2.bias"])
    assert torch.equal(block.scale2, theirs["encoder.layer.1.layer_scale2.lambda1"])
    assert torch.equal(tiny.classifier.part.weight, before)


def test_download_with_the_wrong_checksum_is_refused(tmp_path, monkeypatch):
    def fake_download(_url, target):
        target.write_bytes(b"not the weights")
    monkeypatch.setattr(rad_dino.urllib.request, "urlretrieve", fake_download)
    with pytest.raises(RuntimeError, match="checksum"):
        rad_dino.fetch_weights(tmp_path / "model.safetensors")
    assert list(tmp_path.iterdir()) == []
