"""Unit tests for the helpers behind scripts/research/* (no data or model files needed)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "scripts" / d) for d in ("research", "")]

import covid_pneumonia_check as cp  # noqa: E402
import download_pneumonia_covid_data as dl  # noqa: E402
import heatmap_localization as hl  # noqa: E402
import label_leakage as ll  # noqa: E402
import lung_changes_check as lc  # noqa: E402
import other_lung_disease_trial as od  # noqa: E402
import results_by_sex as rs  # noqa: E402
import shortcut_stress as ss  # noqa: E402
import silicosis_check as sc  # noqa: E402
import silicosis_pilot as sp  # noqa: E402
import site_adaptation as sa  # noqa: E402


def test_fit_offset_logreg_learns_a_correction_on_top_of_the_global_logit():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] > 0).astype(float)
    z = np.zeros(400)
    w, b = sa.fit_offset_logreg(X, z, y, lam=0.01)
    assert w[0] > 1 and abs(w[1]) < 0.5 and abs(w[2]) < 0.5

    # Heavy shrinkage leaves only the intercept: the global logit is kept as is.
    w, b = sa.fit_offset_logreg(X, z + 2.0, y, lam=1e6)
    assert np.allclose(w, 0, atol=1e-3)
    base_rate = y.mean()
    assert b == pytest.approx(np.log(base_rate / (1 - base_rate)) - 2.0, abs=0.01)


def test_box_mask_clips_to_the_image():
    m = hl.box_mask([(2, 1, 5.5, 3), (8, 8, 20, 20)], size=(10, 10))
    assert m.shape == (10, 10)
    assert m[1:3, 2:6].all() and not m[0].any() and not m[3, 2]
    assert m[8:, 8:].all()


def test_localization_hit_energy_and_baseline():
    region = np.zeros((10, 10), bool)
    region[:, :5] = True
    lesion = np.zeros((10, 10), bool)
    lesion[0:2, 0:2] = True
    cam = np.zeros((10, 10))
    cam[1, 1] = 3.0
    cam[5, 3] = 1.0
    cam[0, 9] = 100.0  # outside the region the model saw: must be ignored
    r = hl.localization(cam, lesion, region)
    assert r["hit"] is True
    assert r["energy"] == pytest.approx(0.75)
    assert r["baseline"] == pytest.approx(4 / 50)
    assert r["lesion_in_view"] == 1.0


def test_stratified_auc_only_compares_pairs_within_a_stratum():
    y = np.array([0, 1, 0, 1])
    score = np.array([0.9, 0.95, 0.1, 0.2])  # pooled AUC 0.75, perfect inside each stratum
    strata = np.array([0, 0, 1, 1])
    auc, coverage = ll.stratified_auc(y, score, strata)
    assert auc == 1.0 and coverage == pytest.approx(0.5)
    auc, coverage = ll.stratified_auc(y, score, np.array([0, 1, 0, 1]))  # strata = label
    assert np.isnan(auc) and coverage == 0


def test_region_masks_keep_away_from_the_lungs():
    corners, frame = ll.REGIONS["corners"], ll.REGIONS["frame"]
    c = ll.SIZE // 2
    assert not corners[c, c] and not frame[c, c]
    assert corners[0, 0] and corners[-1, -1] and not corners[0, c]
    assert frame[0, c] and frame[c, 0]


@pytest.fixture
def film():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (600, 500), dtype=np.uint8)).convert("RGB")


def test_perturbations_return_rgb_images_of_the_expected_size(film):
    rng = np.random.default_rng(0)
    for name, fn in ss.PERTURBATIONS.items():
        out = fn(film, rng)
        assert out.mode == "RGB", name
        if name.startswith(("downsampled", "256 px", "photographed")):
            assert max(out.size) == 256, name
        elif name.startswith("dark border"):
            assert out.size == (500 + 2 * 48, 600 + 2 * 48)
        else:
            assert out.size == film.size, name
    assert np.array_equal(np.asarray(ss.PERTURBATIONS["clean"](film, rng)), np.asarray(film))


def test_handwriting_only_touches_its_own_part_of_the_film():
    blank = Image.new("RGB", (400, 400), (0, 0, 0))
    outside = np.asarray(ss.text_outside_lungs(blank, None).convert("L"))
    over = np.asarray(ss.text_over_lung(blank, None).convert("L"))
    assert outside[110:320].max() == 0 and outside[320:].max() > 0  # bottom band and top corner only
    assert over[100:200, 220:].max() > 0 and over[:, :200].max() == 0


def test_summarise_reports_shifts_relative_to_the_clean_gap():
    rows = []
    for i in range(20):
        label = i % 2
        clean = 2.0 if label else -2.0
        for p in ss.PERTURBATIONS:
            logit = clean + (1.0 if p == "photographed film" else 0.0)
            rows.append({"filepath": f"f{i}", "label": label, "model": "v2", "perturbation": p, "logit": logit})
    s = ss.summarise(pd.DataFrame(rows), {"v2": 0.5}).set_index("perturbation")
    photo = s.loc["photographed film"]
    assert photo.shift_non_tb == pytest.approx(0.25) and photo.shift_tb == pytest.approx(0.25)
    assert photo.non_tb_newly_flagged == 0 and photo.tb_newly_missed == 0
    assert s.loc["lead marker"].shift_non_tb == 0
    assert (s.auc_clean == 1).all()


def test_first_copies_points_repeats_at_the_first_film():
    a, b, noise = np.random.default_rng(0).normal(size=(3, 4096))
    thumbs = np.stack([a, b, a + 0.05 * noise, a + 1.0 * noise])
    thumbs /= np.linalg.norm(thumbs, axis=1, keepdims=True)
    assert sc.first_copies(thumbs).tolist() == [0, 1, 0, 3]


def test_flag_rate_interval_is_honest_when_every_film_is_flagged():
    r = sc.flag_rate(pd.DataFrame({"flagged": [True] * 10}))
    assert (r["films"], r["flagged_as_tb"], r["share"]) == (10, 10, 1.0)
    assert 0.6 < r["ci95_low"] < 0.8 and r["ci95_high"] == pytest.approx(1.0)


def test_false_alarms_uses_the_cutoff_that_catches_ninety_percent():
    silicosis = np.arange(1.0, 11.0)  # catching 9 of the 10 puts the cut-off between 1 and 2
    assert sp.false_alarms(silicosis, np.array([0.0, 1.0, 5.0, 20.0])) == 0.5
    assert sp.false_alarms(silicosis, np.array([-3.0, 0.5])) == 0.0


def test_score_unseen_never_trains_on_the_held_out_source(monkeypatch):
    source = np.repeat(["a", "b", "c"], 6)
    group = np.tile(["silicosis", "silicosis_pattern", "silicosis", "clear", "other_dust_disease", "borderline"], 3)
    X = np.arange(18, dtype=float)[:, None]  # each film's only feature is its own row number
    seen = []
    monkeypatch.setattr(sp, "fit", lambda *parts: seen.append([p.ravel().tolist() for p in parts]) or (lambda F: F[:, 0]))
    tb_test = {"tb": np.array([[100.0]]), "non_tb": np.array([[200.0]])}

    r = sp.score_unseen(X, group, source, "b", np.array([[-1.0]]), tb_test)
    assert seen[0] == [[0, 1, 2, 12, 13, 14], [3, 4, 15, 16], [-1.0]]  # borderline films are left out
    assert r["films"].tolist() == [6, 7, 8, 9, 10, 11] and r["n"] == 6
    assert (r["tb"].tolist(), r["non_tb"].tolist()) == ([100.0], [200.0])

    r = sp.score_unseen(X, group, source, "b", np.array([[-1.0]]), tb_test, n=4, seed=1)
    assert r["n"] == 4 and len(set(seen[1][0])) == 4 and set(seen[1][0]) <= {0, 1, 2, 12, 13, 14}
    assert seen[1][1:] == seen[0][1:]


def test_fit_relies_on_the_disease_more_than_on_the_source():
    ratios = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        silicosis, same_source, tb_set = (rng.normal(size=(n, 2)) for n in (40, 10, 400))
        silicosis += 4  # column 0 shows the disease, column 1 the source, equally clearly
        same_source[:, 1] += 4
        score = sp.fit(silicosis, same_source, tb_set)
        s, o, t = (score(F).mean() for F in (silicosis, same_source, tb_set))
        ratios.append((s - o) / (o - t))
    assert np.mean(ratios) > 2  # about 1.2 if every film without silicosis had the same weight


def test_fit_copes_with_an_encoder_whose_features_are_mostly_zero():
    rng = np.random.default_rng(0)
    silicosis, rest = np.zeros((2, 20, 10))
    silicosis[:, 0], rest[:, 0] = rng.normal(3, 1, 20), rng.normal(0, 1, 20)
    score = sp.fit(silicosis, rest[:10], rest[10:])
    assert np.isfinite(score(rest)).all() and score(silicosis).mean() > score(rest).mean()


def test_silicosis_summary_pools_sources_by_their_number_of_films():
    group = np.array(["silicosis"] * 4 + ["clear"] * 2 + ["silicosis_pattern"] * 2 + ["borderline"])
    source = np.array(["a"] * 6 + ["b"] * 3)
    results = [
        {"source": "a", "films": np.array([5.0, 5, 5, 5, 1, 9]), "tb": np.array([0.0, 9]), "non_tb": np.array([0.0, 0])},
        {"source": "b", "films": np.array([5.0, 5, 0]), "tb": np.array([9.0, 9]), "non_tb": np.array([0.0, 9])},
    ]
    s = sp.summarise(results, group, source)
    assert s["same_source_auc"] == 0.5  # source b has no film without dust disease to compare with
    assert s["tb_called_silicosis"] == pytest.approx((0.5 * 4 + 1.0 * 2) / 6)
    assert s["non_tb_called_silicosis"] == pytest.approx((0.0 * 4 + 0.5 * 2) / 6)


def test_covid_pneumonia_films_are_one_per_patient_large_and_adult(tmp_path):
    def film(name, side=600):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        Image.new("L", (side, side + 50)).save(path) if path.suffix == ".png" else path.write_bytes(b"")

    covid = "Pneumonia/Viral/COVID-19"
    for name, side in (("a1.png", 400), ("a2.png", 600), ("a3.png", 700), ("b.png", 600), ("c.png", 600)):
        film(f"covidchest/{name}", side)
    pd.DataFrame([(covid, "PA", "A", "a1.png"), (covid, "AP", "A", "a2.png"), (covid, "PA", "A", "a3.png"),
                  ("Tuberculosis", "PA", "B", "b.png"), (covid, "PA", "C", "c.png"), (covid, "PA", "D", "not_downloaded.png")],
                 columns=["finding", "view", "patientid", "filename"]).to_csv(tmp_path / "covidchest/metadata.csv", index=False)
    nih = {"adult": "00000001_000.png", "same_adult": "00000001_004.png", "child": "00000002_000.png", "normal": "00000003_000.png"}
    for name in nih:
        film(f"rsna_sample/{name}.png")
    pd.DataFrame([("adult", "Lung Opacity", "PA", 40), ("adult", "Lung Opacity", "PA", 40), ("same_adult", "Lung Opacity", "AP", 41),
                  ("child", "Lung Opacity", "PA", 9), ("normal", "Normal", "PA", 40)],
                 columns=["patientId", "class", "position", "age"]).to_csv(
        tmp_path / "rsna_sample/stage2_train_metadata.csv", index=False)
    (tmp_path / "rsna_sample/pneumonia-challenge-dataset-mappings_2018.json").write_text(
        json.dumps([{"subset_img_id": k, "img_id": v} for k, v in nih.items()]))
    for name in ("P1_1.dcm", "P1_2.dcm", "P2_1.dcm"):
        film(f"covid_ar/{name}")

    films = cp.list_films(tmp_path)
    assert [p.name for p in films.file] == ["a2.png", "c.png", "adult.png", "P1_1.dcm", "P2_1.dcm"]
    assert films.group.tolist() == ["covid", "covid", "pneumonia", "covid", "covid"]


def test_other_lung_disease_trial_learns_a_third_answer_and_tabulates_it_correctly(monkeypatch):
    """The other disease looks like TB (feature 0) plus something of its own (feature 1), which only training on it reveals."""
    rng = np.random.default_rng(0)
    cloud = lambda n, x, own=0: rng.normal(size=(n, 4)) * np.array([0.3, 1, 1, 1]) + np.array([x, own, 0, 0])
    tb_set = (np.concatenate([cloud(2000, 0), cloud(20, 3.5, 6), cloud(500, 3)]),
              np.repeat([od.HEALTHY, od.OTHER_DISEASE, od.TB], [2000, 20, 500]))
    rsna = cloud(800, 3.5, 6), np.full(800, od.OTHER_DISEASE)
    val = np.concatenate([cloud(200, 0), cloud(100, 3)]), np.repeat([0, 1], [200, 100])
    tests = {"covid": cloud(80, 3.5, 6), "healthy": cloud(90, 0), "TB, montgomery": cloud(50, 3), "TB, india_dadb": cloud(60, 3)}

    monkeypatch.setitem(od.MODELS, "v2.1", (False, 0))
    scores = pd.concat(od.run(m, tb_set, rsna, val, tests) for m in ("v2.1", od.FINAL))
    flagged, other, auc = od.table(scores, "flagged_as_tb"), od.table(scores, "called_other_disease"), od.auc_table(scores)
    for (g, m), d in scores.groupby(["group", "model"]):
        assert flagged.loc[g, m] == d.flagged_as_tb.mean()
    assert list(flagged.columns) == ["v2.1", od.FINAL] and list(flagged.index) == list(tests)
    assert flagged.loc["covid", "v2.1"] > 0.5 > 0.1 > flagged.loc["covid", od.FINAL]
    assert other.loc["covid", od.FINAL] > 0.9 and other.loc[["healthy", "TB, montgomery"], od.FINAL].max() < 0.1
    assert flagged.loc["TB, montgomery", od.FINAL] > 0.8
    assert set(auc.index) == {"covid", "healthy"} and auc.loc["covid", od.FINAL] > 0.9
    assert od.change(scores, "covid").startswith("-")

    # Dust-disease films that look exactly like TB pull the TB probability of real TB down, the more so the heavier they count
    p = {w: od.run(od.FINAL, tb_set, rsna, val, tests, cloud(100, 3), w).groupby("group").tb_probability.mean()["TB, montgomery"]
         for w in (0, 1, 50)}
    assert p[0] == scores[scores.model == od.FINAL].groupby("group").tb_probability.mean()["TB, montgomery"]
    assert p[0] > p[1] > p[50] + 0.1


def test_second_check_labels_any_disease_and_leaves_the_tb_flags_alone():
    rng = np.random.default_rng(0)
    cloud = lambda n, tb=0, other=0: rng.normal(size=(n, 3)) + np.array([tb, other, 0])
    films = np.concatenate([cloud(1000), cloud(200, tb=5), cloud(200, other=5)]), np.repeat([od.HEALTHY, od.TB, od.OTHER_DISEASE], [1000, 200, 200])
    val = np.concatenate([cloud(500), cloud(50, tb=5), cloud(50, other=5)]), np.repeat([od.HEALTHY, od.TB, od.OTHER_DISEASE], [500, 50, 50])
    tests = {"healthy": cloud(500), "TB": cloud(100, tb=5), "covid": cloud(100, other=5)}
    tb_model = (lambda F: np.c_[1 - (F[:, 0] > 4), F[:, 0] > 4].astype(float)), 0.5  # misses the TB films below 4

    check = lc.second_check(*films, *val)
    scores = lc.run("toy", check, tests, tb_model)
    assert (scores.flagged_as_tb == np.concatenate([F[:, 0] > 4 for F in tests.values()])).all()
    t = lc.summarise(scores).set_index("group")
    assert 0.05 < t.share["healthy"] < 0.15 and t.share["covid"] > 0.95 and t.share["TB"] > 0.8
    assert t.not_flagged["TB"] == (tests["TB"][:, 0] <= 4).sum() and t.flagged_or_labelled["TB"] > t.flagged_as_tb["TB"]
    assert lc.auc_with_range(scores, "changes_score", "covid", "healthy").startswith(("0.99", "1.0"))

    # The plain weights that the app uses give the same scores as the fitted scaler and regression
    probs = od.fit(films[0], films[1] != od.HEALTHY, val[0], val[1] != od.HEALTHY)[0]
    assert np.allclose(scores.changes_score, probs(np.concatenate(list(tests.values())))[:, 1], atol=1e-9)


def test_second_check_pairs_altered_films_with_the_right_answers(tmp_path, monkeypatch):
    kinds = ["healthy", "sick_but_no_tb", "tb"]
    films = pd.DataFrame([{"filepath": f"{i}.png", "split": "train" if i < 60 else "val", "subgroup": kinds[i % 3], "label": int(i % 3 == 2)}
                          for i in range(90)])
    films.to_csv(tmp_path / "manifest.csv", index=False)
    feature = {p: np.array([i % 3], np.float32) for i, p in enumerate(films.filepath)}  # gives the film's kind away
    monkeypatch.setattr(lc, "SHARP_COPIES", 15)
    monkeypatch.setattr(lc, "stored", lambda name: {p: feature[p] for p in films.filepath[films.split == "train"]})
    F, y = lc.sharpened_copies(tmp_path / "manifest.csv")
    assert len(y) == 30 and (y == od.TB).sum() == 15
    assert (y == np.array([od.HEALTHY, od.OTHER_DISEASE, od.TB])[F[:, 0].astype(int)]).all()

    shuffled = films.filepath[films.split == "val"].sample(frac=1, random_state=0)
    clean = np.stack([feature[p] for p in shuffled])
    np.savez(tmp_path / "s.npz", **{"filepaths": shuffled.to_numpy(str), "feat|clean": clean, "feat|sharpened": clean + 1, "v1|clean": clean[:, 0]})
    check = {"weights": np.array([1.0]), "intercept": -0.5, "cut_off": 0.5}  # "changes" from 0.5 up
    t = lc.on_altered_films({"toy": check}, tmp_path / "manifest.csv", tmp_path / "s.npz").toy
    assert t.to_dict() == {("clean", "healthy"): 0, ("clean", "sick_but_no_tb"): 1, ("sharpened", "healthy"): 1, ("sharpened", "sick_but_no_tb"): 1}


def test_answers_reads_the_tb_set_labels():
    films = pd.DataFrame({"label": [0, 0, 1], "subgroup": ["healthy", "sick_but_no_tb", "tb"]})
    assert od.answers(films).tolist() == [od.HEALTHY, od.OTHER_DISEASE, od.TB]


def test_rsna_training_films_share_nobody_with_the_test_films():
    rng = np.random.default_rng(0)
    films = [{"patientId": f"{i:05d}", "person": str(rng.integers(3000)), "class": dl.RSNA_CLASSES[i % 3],
              "position": "PA" if i % 2 else "AP", "age": str(rng.integers(5, 80))} for i in range(9000)]
    test, train = dl.rsna_test_films(films), dl.rsna_train_films(films, per_class_and_view=100)
    assert len(test) == 900 and len(train) == 600
    assert not {r["person"] for r in test} & {r["person"] for r in train}
    assert min(int(r["age"]) for r in train) >= 15
    groups = [(r["class"], r["position"]) for r in train]
    assert {groups.count(g) for g in set(groups)} == {100} and len(set(groups[:6])) == 6
    assert len({(r["person"], *g) for r, g in zip(train, groups)}) == 600


def test_montgomery_note_gives_sex_and_age():
    assert rs.read_montgomery_note("Patient's Sex: F \nPatient's Age: 027Y\nnormal\n") == ("F", 27)
    assert rs.read_montgomery_note("Patient's Sex: O\nPatient's Age: 004Y\nTB, 45 Y old scar\n") == ("O", 4)


def test_women_are_compared_with_men_of_the_same_diagnosis_only():
    def people(group, sex, n, flagged):
        return pd.DataFrame({"group": group, "sex": sex, "flagged": np.arange(n) < flagged})

    # Each diagnosis is flagged equally often in both sexes, but more of the women are ill
    mixed = pd.concat([people("ill", "F", 80, 40), people("ill", "M", 20, 10), people("well", "F", 20, 2), people("well", "M", 80, 8)])
    assert mixed[mixed.sex == "F"].flagged.mean() > 2 * mixed[mixed.sex == "M"].flagged.mean()
    ratio, p = rs.women_against_men(mixed, ["group"])
    assert ratio == pytest.approx(1) and p > 0.7

    # 10 of 20 against 5 of 20: odds ratio 3, chi-square (2.5 - 0.5)^2 / 2.404; a group of one sex adds nothing
    unequal = pd.concat([people("ill", "F", 20, 10), people("ill", "M", 20, 5), people("well", "F", 9, 9), people("ill", "O", 5, 5)])
    ratio, p = rs.women_against_men(unequal, ["group"])
    assert ratio == pytest.approx(3) and p == pytest.approx(0.1971, abs=1e-4)
