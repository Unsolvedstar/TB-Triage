import json

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import roc_auc_score

import scripts.rad_dino_probe as probe
import src.eval_cross_source as evaluation
from src.dataset import build_transforms, film_format
from src.preprocess_cache import build_cache
from src.rad_dino import RadDinoClassifier

DIM, PARTS = 768, 16


@pytest.fixture
def tiny(monkeypatch):
    """A one-layer network in place of RAD-DINO, whose weights are a 346 MB download."""
    def build(architecture, pretrained=True):
        torch.manual_seed(0)
        model = RadDinoClassifier(dim=DIM, depth=1, heads=12, grid=5)
        for p in model.encoder.parameters():
            torch.nn.init.normal_(p, std=0.02)
        return model
    monkeypatch.setattr(probe, "build_model", build)
    monkeypatch.setattr(evaluation, "build_model", build)


@pytest.fixture
def hospitals(tmp_path, monkeypatch):
    """A store and a manifest of four hospitals, each with a look of its own. TB shows in 2 of a film's 16 parts,
    and the last hospital has healthy films only."""
    rng, rows, parts = np.random.default_rng(0), [], []
    signs = rng.normal(size=DIM)
    for h in ("a", "b", "c", "healthy only"):
        look = 2 * rng.normal(size=DIM)
        for i in range(24):
            tb = int(h != "healthy only" and i % 2)
            x = look + 3 * rng.normal(size=(PARTS, DIM))
            x[rng.choice(PARTS, 2, replace=False)] += tb * signs
            parts.append(x)
            rows.append({"filepath": f"{h} {i}.png", "label": tb, "split": "val" if i < 8 else "train", "source": h})
    df = pd.DataFrame(rows)
    folder = tmp_path / "store"
    folder.mkdir()
    for n, at in enumerate((0, 60)):  # two files, so that rows are counted across them
        part = slice(at, (60, len(df))[n])
        np.savez(folder / f"{n}.npz", paths=df.filepath.to_numpy(str)[part], film=np.zeros((len(df[part]), 2 * DIM)),
                 parts=np.float16(parts[part]))
    df.to_csv(tmp_path / "films.csv", index=False)
    monkeypatch.setattr(probe, "FEATURES", folder)
    return df, probe.Store(), tmp_path / "films.csv"


def test_every_hospital_counts_the_same_within_its_class():
    group = np.array(["a/1"] * 2 + ["b/1"] * 6 + ["a/0"] * 10 + ["b/0"] * 1 + ["c/0"] * 5)
    weight = probe.film_weights(group)
    total = {g: weight[group == g].sum() for g in np.unique(group)}
    assert weight.mean() == pytest.approx(1)
    assert total["a/1"] == pytest.approx(total["b/1"]) and total["a/1"] == pytest.approx(len(group) / 4)
    assert total["a/0"] == pytest.approx(total["c/0"]) and total["b/0"] == pytest.approx(len(group) / 6)


def test_cut_off_finds_the_share_of_tb_as_a_mean_over_hospitals():
    hospital, y = np.array(["a"] * 10 + ["b"] * 100 + ["b"]), np.array([1] * 110 + [0])
    scores = np.r_[np.arange(10), np.arange(100, 200), 999].astype(float)
    assert probe.cut_off(hospital, y, scores, 0.95) == 1  # 9 of 10 at a, all at b
    assert probe.cut_off(hospital, y, scores, 1.0) == 0


def test_a_hospital_is_scored_by_a_layer_that_never_saw_it(monkeypatch):
    hospital = np.array(["a"] * 4 + ["b"] * 6 + ["tb only"] * 3)
    y = np.array([0, 1] * 5 + [1] * 3)
    X = torch.arange(13.0).view(13, 1, 1)
    seen = []
    monkeypatch.setattr(probe, "fit_parts", lambda X, y, weight: seen.append(X.flatten().tolist()) or (torch.ones(1), torch.zeros(1)))
    rows, scores = probe.unseen_scores(X, hospital, y)
    assert seen == [[float(i) for i in range(4, 13)], [float(i) for i in (*range(4), 10, 11, 12)]]
    assert rows.tolist() == list(range(10)) and scores == pytest.approx(np.arange(10.0))


def test_size_of_a_hospital_does_not_change_the_main_directions(hospitals):
    df, store, _ = hospitals
    small = probe.moments(store, probe.groups(df.source, df.label))
    n, total, products = small["a/0"]
    big = probe.main_directions({**small, "a/0": (10 * n, 10 * total, 10 * products)})
    for one, other in zip(probe.main_directions(small), big):
        assert torch.allclose(one.abs(), other.abs(), atol=1e-4)


def test_store_can_be_limited_to_some_films(hospitals):
    df, store, _ = hospitals
    wanted = df.filepath.iloc[[70, 3, 59, 60]]
    some = probe.Store(only={*wanted, "not stored.png"})
    rows = sorted([70, 3, 59, 60])
    assert some.paths.tolist() == df.filepath.iloc[rows].tolist()
    assert torch.equal(torch.cat([x for _, x in some.blocks()]), torch.cat([x for _, x in store.blocks()])[rows])
    assert [at for at, _ in some.blocks()] == [0, 2] and some.film_features().shape == (4, 2 * DIM)


def test_fitted_model_scores_films_as_the_recipe_does(hospitals, tiny, tmp_path):
    df, store, manifest = hospitals
    probe.fit(str(manifest), tmp_path / "out", 0.95)

    model, config = evaluation.load_classifier(tmp_path / "out", "best_model.pt", "config.json", torch.device("cpu"))
    assert model.encoder.cls.dtype == torch.float32  # stored in half precision, used in single
    parts = torch.cat([x for _, x in store.blocks()])
    with torch.no_grad():
        scores = model.classifier.log_odds(model.classifier.part(parts)[..., 0])
    val, train = (df.split == s for s in ("val", "train"))
    assert config["training"]["val_auc"] == pytest.approx(roc_auc_score(df.label[val], scores[val.to_numpy()]), abs=1e-6)
    assert config["training"]["val_auc"] > 0.9
    assert config["training"]["n_train"] == train.sum() and config["training"]["cut_off_from_unseen"] == ["a", "b", "c"]
    flagged = torch.sigmoid(scores).numpy() >= config["triage_threshold"]
    assert flagged[train & (df.label == 1)].mean() >= 0.95 and flagged[train & (df.label == 0)].mean() < 0.3
    own = config["thresholds"]  # for the shares of TB that a site can choose
    assert list(own) == ["0.85", "0.9", "0.95", "0.97"] and own["0.95"] == config["triage_threshold"]
    assert sorted(own.values(), reverse=True) == list(own.values())


def test_rsnas_films_count_as_one_hospital_wherever_they_were_downloaded(hospitals, tiny, tmp_path):
    df, _, manifest = hospitals
    fitted = []
    for names in (["rsna"], ["rsna", "kaggle_rsna"]):
        healthy = np.flatnonzero(df.source == "healthy only")
        df.loc[healthy, "source"] = np.resize(names, len(healthy))
        df.to_csv(manifest, index=False)
        probe.fit(str(manifest), tmp_path / "out", 0.95)
        fitted.append(json.loads((tmp_path / "out" / "config.json").read_text()))
        df.loc[healthy, "source"] = "healthy only"
    assert fitted[0]["triage_threshold"] == fitted[1]["triage_threshold"]
    assert fitted[0]["training"]["val_auc"] == fitted[1]["training"]["val_auc"]
    assert fitted[1]["training"]["sources"]["kaggle_rsna"] == 8  # the model card still names both


def test_fit_needs_the_features_of_every_film(hospitals, tmp_path):
    df, _, manifest = hospitals
    pd.concat([df, df.tail(1).assign(filepath="new.png")]).to_csv(manifest, index=False)
    with pytest.raises(SystemExit, match="1 films have no features"):
        probe.fit(str(manifest), tmp_path / "out", 0.95)


def test_features_are_made_once_and_equal_what_the_app_computes(tiny, make_xray_png, monkeypatch, tmp_path):
    paths = [str(make_xray_png(f"{i}.png", size=300, seed=i)) for i in range(3)]
    fmt = film_format(probe.ARCH)
    monkeypatch.setattr(probe, "build_cache", lambda paths, folder, workers, fmt: build_cache(paths, folder, 1, use_lung_crop=False, fmt=fmt))
    monkeypatch.setattr(probe, "cache_dir_for", lambda architecture: tmp_path / "cache")
    probe.make_features(paths[:2], tmp_path / "store")
    probe.make_features(paths, tmp_path / "store")
    store = probe.Store(tmp_path / "store")
    assert store.paths.tolist() == paths
    with pytest.raises(SystemExit, match="could not be prepared:\nmissing.png"):
        probe.make_features([*paths, "missing.png"], tmp_path / "store")

    from PIL import Image
    x = torch.stack([build_transforms(train=False, fmt=fmt)(Image.open(p).convert("RGB")) for p in paths])
    model = probe.build_model(probe.ARCH).eval()
    with torch.no_grad():
        _, scores, film = model.read(x)
        stored = model.classifier.part(torch.cat([p for _, p in store.blocks()]))[..., 0]
    assert np.allclose(store.film_features(), film, atol=1e-5)
    assert torch.allclose(stored, scores.flatten(1), atol=1e-2)
