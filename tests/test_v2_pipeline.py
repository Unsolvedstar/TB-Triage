"""Tests for the v2 model pipeline: CXR backbone wiring, frozen-trunk training,
linear-probe folding, the preprocessing cache and the multi-source manifest."""
import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scripts.build_training_manifest import RSNA_REPEATS, build, drop_overlap, rsna_sick_rows, shenzhen_rows, tbx11k_rows
from scripts.check_split_overlap import best_matches
from scripts.compare_models import ensemble
from scripts.deploy_model import deploy
from scripts.evaluate_model import reports_from_probs
from src.evaluation import auc_within_sources
from scripts.linear_probe import fold_into_classifier
from src.dataset import IMAGENET_MEAN, IMAGENET_STD, TBChestXrayDataset, _preprocess
from src.gradcam import get_target_layer, heatmap_rgba
from src.model import ToCXRRange, build_model
from src.ood import extract_features
from src.preprocess_cache import build_cache, cache_path, preprocess_to_array
from src.train import _set_train_mode, forward_with_frozen_trunk, freeze_trunk, train


def test_cxr_backbone_shapes_and_shared_hooks():
    model = build_model("densenet121_cxr", pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert model(x).shape == (2, 2)
        assert extract_features(model, "densenet121_cxr", x).shape == (2, 1024)
    assert model.features.conv0.in_channels == 1
    assert get_target_layer(model, "densenet121_cxr") is model.features.norm5


def test_to_cxr_range_maps_imagenet_normalised_gray_to_xrv_range():
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    gray = torch.tensor([0.0, 0.5, 1.0]).view(1, 1, 1, 3).expand(1, 3, 1, 3)
    out = ToCXRRange()((gray - mean) / std)
    assert out.shape == (1, 1, 1, 3)
    assert torch.allclose(out.flatten(), torch.tensor([-1024.0, 0.0, 1024.0]), atol=1e-3)


def test_frozen_trunk_forward_matches_full_forward_and_freezes_prefix():
    torch.manual_seed(0)
    model = build_model("densenet121", pretrained=False).eval()
    k = freeze_trunk(model, "densenet121", "denseblock4")
    assert k > 0
    assert not any(p.requires_grad for p in model.features.conv0.parameters())
    assert all(p.requires_grad for p in model.features.denseblock4.parameters())
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(forward_with_frozen_trunk(model, x, k), model(x), atol=1e-5)
    with pytest.raises(ValueError):
        freeze_trunk(model, "densenet121", "not_a_block")
    with pytest.raises(ValueError):
        freeze_trunk(build_model("resnet18", pretrained=False), "resnet18", "layer4")


def test_fold_into_classifier_reproduces_logistic_regression():
    rng = np.random.default_rng(0)
    model = build_model("densenet121", pretrained=False).eval()
    x = torch.randn(12, 3, 64, 64)
    with torch.no_grad():
        feats = extract_features(model, "densenet121", x).numpy()
    y = np.array([0, 1] * 6)
    feats = feats + y[:, None] * rng.normal(0, 0.5, feats.shape[1])  # make classes separable-ish
    scaler = StandardScaler().fit(feats)
    clf = LogisticRegression(C=0.1, max_iter=2000).fit(scaler.transform(feats), y)
    expected = clf.predict_proba(scaler.transform(feats))[:, 1]

    fold_into_classifier(model, "densenet121", scaler, clf)
    with torch.no_grad():
        # same features (classifier change does not affect them), pushed through the folded head
        got = torch.softmax(model.classifier(torch.tensor(feats, dtype=torch.float32)), dim=1)[:, 1].numpy()
    assert np.allclose(got, expected, atol=1e-4)


def test_cache_round_trip_matches_live_preprocessing(make_xray_png, tmp_path):
    paths = [str(make_xray_png(f"x{i}.png", size=120, seed=i)) for i in range(3)]
    report = build_cache(paths, tmp_path / "cache", workers=1, use_lung_crop=False)
    assert report == {"total": 3, "built": 3, "errors": []}
    cached = np.asarray(Image.open(cache_path(paths[0], tmp_path / "cache")))
    live = np.asarray(preprocess_to_array(Image.open(paths[0])))
    assert cached.shape == (224, 224) and np.array_equal(cached, live)
    # second run is a no-op
    assert build_cache(paths, tmp_path / "cache", workers=1, use_lung_crop=False)["built"] == 0


def test_dataset_reads_from_cache(sample_manifest, tmp_path):
    df = pd.read_csv(sample_manifest)
    build_cache(df["filepath"].tolist(), tmp_path / "cache", workers=1, use_lung_crop=False)
    ds = TBChestXrayDataset(str(sample_manifest), split="val", cache_dir=tmp_path / "cache")
    image, label = ds[0]
    assert image.shape == (3, 224, 224) and label.item() in (0, 1)
    missing = TBChestXrayDataset(str(sample_manifest), split="val", cache_dir=tmp_path / "empty")
    with pytest.raises(FileNotFoundError):
        missing[0]


def test_cached_preprocessing_equals_uncached_transform(make_xray_png):
    """The app scores uploads through the uncached path; training reads the cache. They must agree."""
    from src.dataset import build_transforms

    img = Image.open(make_xray_png("a.png", size=150, seed=7))
    live = build_transforms(train=False)(img.convert("RGB"))
    cached = build_transforms(train=False, cached=True)(preprocess_to_array(img).convert("RGB"))
    assert torch.allclose(live, cached, atol=1e-6)
    assert _preprocess(img.convert("RGB")).size[0] < 150  # border crop happened


def test_train_with_cache_freeze_and_external_eval(sample_manifest, tmp_path, monkeypatch):
    import src.train as train_mod

    df = pd.read_csv(sample_manifest).assign(source="synthetic", subgroup="x")
    manifest = tmp_path / "m.csv"
    df.to_csv(manifest, index=False)
    ext = df[df.split == "test"].assign(split="test")
    ext_path = tmp_path / "ext.csv"
    ext.to_csv(ext_path, index=False)
    monkeypatch.setattr(train_mod, "EXTERNAL_SETS", {"elsewhere": str(ext_path)})
    build_cache(df["filepath"].tolist(), tmp_path / "cache", workers=1, use_lung_crop=False)

    config = train(epochs=1, batch_size=4, lr=1e-3, arch="densenet121", target_sensitivity=0.9, num_workers=0,
                   manifest=str(manifest), ckpt_dir=tmp_path / "ck", out_dir=tmp_path / "out", pretrained=False,
                   use_lung_crop=False, cache_dir=str(tmp_path / "cache"), freeze_until="denseblock4", cosine=True,
                   weight_decay=1e-4, eval_external=True, version="test-v", n_boot=20)
    assert config["version"] == "test-v"
    assert config["training"]["sources"] == {"synthetic": 8}
    card = json.loads((tmp_path / "ck" / "model_card.json").read_text())
    assert set(card) == {"internal_test", "elsewhere"}
    assert "flag_rate_by_subgroup" in card["internal_test"]


def test_manifest_builder_merges_sources(tmp_path):
    sources = pd.DataFrame([
        {"filepath": str(tmp_path / "k0.png"), "label": 0, "label_name": "Normal", "split": "train", "source": "rsna"},
        {"filepath": str(tmp_path / "k1.png"), "label": 1, "label_name": "Tuberculosis", "split": "test", "source": "belarus"},
        {"filepath": str(tmp_path / "ChinaSet_old.png"), "label": 1, "label_name": "Tuberculosis", "split": "train", "source": "shenzhen"},
    ])
    cxr = tmp_path / "ChinaSet_AllFiles" / "CXR_png"
    cxr.mkdir(parents=True)
    tbx = tmp_path / "tbx" / "tbx11k-simplified"
    (tbx / "images").mkdir(parents=True)
    for p in ["k0.png", "k1.png", "ChinaSet_old.png"]:
        (tmp_path / p).touch()
    for n in ["CHNCXR_0001_0.png", "CHNCXR_0002_1.png"]:
        (cxr / n).touch()
    meta = []
    for i, (t, src) in enumerate([("healthy", "train"), ("tb", "train"), ("sick_but_no_tb", "train")] +
                                 [(t, "val") for t in ("healthy", "sick_but_no_tb", "tb") for _ in range(2)]):
        name = f"{t[0]}{i:04d}.png"
        (tbx / "images" / name).touch()
        meta.append({"fname": name, "source": src, "image_type": t})
        if t == "tb":
            meta.append({"fname": name, "source": src, "image_type": t})  # one row per bbox
    pd.DataFrame(meta).to_csv(tbx / "data.csv", index=False)

    df = build(sources, tmp_path, tmp_path / "tbx")
    assert not df["filepath"].str.contains("ChinaSet_old").any()  # old partial Shenzhen rows replaced
    assert set(df[df.source == "shenzhen"]["split"]) == {"train"}
    assert df[df.source == "shenzhen"]["label"].tolist() == [0, 1]
    t = df[df.source == "tbx11k"]
    assert len(t) == 9 and not t["filepath"].duplicated().any()
    assert t[t.subgroup == "sick_but_no_tb"]["label"].eq(0).all() and t[t.subgroup == "tb"]["label"].eq(1).all()
    assert set(t[t.subgroup == "healthy"]["split"]) == {"train", "val", "test"}
    assert {"kaggle_rsna", "kaggle_belarus"} <= set(df["source"])
    assert shenzhen_rows(tmp_path / "nowhere").empty
    with pytest.raises(FileNotFoundError):
        tbx11k_rows(tmp_path / "nowhere")


def test_v3_manifest_adds_rsnas_sick_films_as_not_tb(tmp_path):
    repeat = min(RSNA_REPEATS)
    films = [{"patientId": "a", "class": "Lung Opacity"}, {"patientId": "b", "class": "No Lung Opacity / Not Normal"},
             {"patientId": "c", "class": "Normal"}, {"patientId": repeat, "class": "Lung Opacity"},
             {"patientId": "not downloaded", "class": "Lung Opacity"}]
    for name in ("a", "b", "c", repeat):
        (tmp_path / f"{name}.png").touch()
    df = rsna_sick_rows(films, tmp_path)
    assert df["filepath"].tolist() == [str(tmp_path / "a.png"), str(tmp_path / "b.png")]
    assert df["subgroup"].tolist() == ["pneumonia", "other_abnormality"]
    assert set(df["label"]) == {0} and set(df["split"]) == {"train"} and set(df["source"]) == {"rsna"}


def test_heatmap_rgba_is_registered_to_the_crop_box():
    cam = np.ones((10, 10), dtype=np.float32)
    rgba = heatmap_rgba(cam, box=(20, 10, 60, 50), image_size=(100, 80))
    assert rgba.shape == (80, 100, 4)
    assert rgba[30, 40, 3] > 200  # inside the box: strong activation is opaque
    assert rgba[5, 5, 3] == 0 and rgba[70, 90, 3] == 0  # outside: transparent
    weak = heatmap_rgba(np.full((10, 10), 0.1, np.float32), (0, 0, 100, 80), (100, 80))
    assert weak[..., 3].max() == 0  # weak evidence never tints the film


def test_best_matches_finds_a_copy_among_distinct_films():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(50, 64)).astype(np.float32)
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    queries = np.stack([ref[17], rng.normal(size=64).astype(np.float32)])
    queries[1] /= np.linalg.norm(queries[1])
    best, idx = best_matches(queries, ref, chunk=1)
    assert idx[0] == 17 and best[0] == pytest.approx(1.0, abs=1e-5)
    assert best[1] < 0.9


def test_drop_overlap_only_removes_evaluation_films(tmp_path):
    df = pd.DataFrame({"filepath": ["a", "b", "c", "d"], "split": ["train", "val", "test", "test"], "label": [0, 1, 0, 1]})
    report = tmp_path / "overlap.csv"
    # "a" is listed too (e.g. a stale report) but is a training film, so it must stay.
    pd.DataFrame({"filepath": ["a", "b", "c"]}).to_csv(report, index=False)
    out = drop_overlap(df, report)
    assert out["filepath"].tolist() == ["a", "d"]


def test_auc_within_sources_ignores_between_site_separation():
    # Site A is all-normal with low scores, site B mixes classes and scores them at random:
    # pooled AUC looks good (it tells the sites apart), within-site AUC shows there is no signal.
    rng = np.random.default_rng(1)
    labels = np.r_[np.zeros(100), rng.integers(0, 2, 200)].astype(int)
    probs = np.r_[rng.uniform(0, 0.2, 100), rng.uniform(0.3, 1.0, 200)]
    sources = np.r_[["a"] * 100, ["b"] * 200]
    out = auc_within_sources(labels, probs, sources, n_boot=50)
    assert list(out) == ["b"]  # single-class source skipped
    assert abs(out["b"]["auc"] - 0.5) < 0.12
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(labels, probs) > 0.7


def test_reports_from_probs_and_ensemble():
    rng = np.random.default_rng(2)
    n = 80
    base = pd.DataFrame({
        "set": ["internal_test"] * n + ["montgomery"] * n,
        "source": ["tbx11k"] * n + ["montgomery"] * n,
        "subgroup": ["x"] * (2 * n),
        "filepath": [f"f{i}" for i in range(2 * n)],
        "label": np.tile([0, 1], n),
    })
    a = base.assign(prob=np.clip(base.label * 0.5 + rng.uniform(0, 0.5, 2 * n), 0, 1))
    b = base.assign(prob=rng.uniform(0, 1, 2 * n))
    report = reports_from_probs(a, threshold=0.5, n_boot=20)
    assert set(report) == {"internal_test", "montgomery"}
    assert report["internal_test"]["auc"] > 0.95
    assert "tbx11k" in report["internal_test"]["auc_within_source"]
    both = ensemble(a, b)
    assert len(both) == len(a) and both["prob"].between(0, 1).all()
    with pytest.raises(ValueError):
        ensemble(a, b.iloc[:-1])


def test_partial_fine_tune_keeps_batchnorm_statistics_fixed():
    torch.manual_seed(0)
    model = build_model("densenet121", pretrained=False)
    n = freeze_trunk(model, "densenet121", "denseblock4")
    before = {k: v.clone() for k, v in model.state_dict().items() if "running_" in k}
    _set_train_mode(model, n)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    loss = forward_with_frozen_trunk(model, torch.randn(4, 3, 64, 64) * 3 + 1, n).sum()
    loss.backward()
    opt.step()
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    # trainable block's BatchNorm affine parameters do still learn
    assert model.features.norm5.weight.requires_grad and model.features.norm5.weight.grad is not None


def test_deploy_model_swaps_checkpoint_keeps_previous_and_retires_ood(tmp_path):
    models, cand = tmp_path / "models", tmp_path / "cand"
    models.mkdir(); cand.mkdir()
    (models / "best_model.pt").write_bytes(b"old-weights")
    (models / "config.json").write_text(json.dumps({"architecture": "densenet121", "triage_threshold": 0.7}))
    (models / "ood_stats.npz").write_bytes(b"old-ood")
    (cand / "best_model.pt").write_bytes(b"new-weights")
    (cand / "config.json").write_text(json.dumps({"architecture": "densenet121_cxr", "triage_threshold": 0.2}))
    report = tmp_path / "new.json"
    report.write_text(json.dumps({"internal_test": {"n": 10, "auc": 0.97, "sensitivity": 0.95, "specificity": 0.9}}))
    prev = tmp_path / "old.json"
    prev.write_text(json.dumps({"internal_test": {"n": 10, "auc": 0.92}}))

    out = deploy(cand, report, models, version="v2", previous_report=prev, previous_tag="v1")

    assert (models / "best_model.pt").read_bytes() == b"new-weights"
    assert (models / "best_model_v1.pt").read_bytes() == b"old-weights"
    cfg = json.loads((models / "config.json").read_text())
    assert cfg["version"] == "v2" and cfg["test_auc"] == 0.97 and cfg["triage_threshold"] == 0.2
    assert json.loads((models / "model_card.json").read_text())["internal_test"]["auc"] == 0.97
    previous = json.loads((models / "previous_model_card.json").read_text())
    assert previous["version"] == "densenet121" and previous["evaluation"]["internal_test"]["auc"] == 0.92
    assert not (models / "ood_stats.npz").exists() and (models / "ood_stats_v1.npz").exists()
    assert out["actions"]

    # a second deploy keeps the model it replaces under the new tag...
    (cand / "best_model.pt").write_bytes(b"newer")
    deploy(cand, report, models, previous_tag="v2")
    assert (models / "best_model_v2.pt").read_bytes() == b"new-weights"
    # ...but never stores a checkpoint twice: re-deploying the same weights saves no new backup
    deploy(cand, report, models, previous_tag="v3")
    assert (models / "best_model_v3.pt").exists()  # "newer" was live and not yet kept
    deploy(cand, report, models, previous_tag="v4")
    assert not (models / "best_model_v4.pt").exists()  # "newer" is already kept as best_model_v3.pt
