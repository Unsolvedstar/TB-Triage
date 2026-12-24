"""
Trial: can the TB model also recognise other lung diseases, and does that cut false TB alarms?

The app's model (v2.1: scripts/linear_probe.py with 1,000 low-resolution copies per class)
answers "TB" or "not TB". It learned "not TB" from healthy films and from the sick films of one collection (TBX11K).
This refits it in two ways and compares them with v2.1:
  * more films: RSNA's pneumonia, other abnormalities and normal films, added as "not TB"
  * three answers: healthy, other lung disease or TB, with and without the RSNA films
A last step also teaches the best of these the open silicosis films, as "other lung disease". Each
silicosis source is then scored by a model that never saw it. It is an experiment: nothing is
saved for the app to use.

The cut-off for TB is set as in linear_probe.py: 95% sensitivity on the validation split. Nobody
in the RSNA test films is in the RSNA training films. Those results still flatter the model: it
can recognise RSNA's films, and its encoder was pre-trained partly on them (src/model.py). The
fair tests are COVID-19, which no model here trains on, silicosis and outside hospitals. Fewer
false alarms can also just mean a stricter cut-off, so the report compares the models a second
time at cut-offs where each catches the same share of the outside hospitals' TB as v2.1 does.

    python scripts/download_pneumonia_covid_data.py covidchest covid_ar rsna_sample rsna_train
    python scripts/research/covid_pneumonia_check.py
    python scripts/research/silicosis_check.py
    python scripts/research/other_lung_disease_trial.py [--report-only]
"""
import argparse
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from check_split_overlap import best_matches, thumbnails
from download_pneumonia_covid_data import RAW_DIR, rsna_table, rsna_test_films, rsna_train_films
from linear_probe import FEATURE_DIR
from silicosis_check import FILMS
from silicosis_pilot import SILICOSIS, film_features
from src.infer import load_model_and_config
from src.lung_changes import network_id
from src.model import build_model
from src.preprocess_cache import CACHE_DIR
from src.train import EXTERNAL_SETS, find_threshold_for_target_sensitivity

TAG = "densenet121_cxr"
LOWRES_COPIES = 1000
HEALTHY, OTHER_DISEASE, TB = 0, 1, 2
SAME_PERSON = 0.92  # thumbnail correlation, as in scripts/check_split_overlap.py
OUTSIDE_TB = ["TB, montgomery", "TB, india_dadb"]  # what the AUC compares the other films with
MODELS = {  # name: (three answers?, RSNA films added)
    "2 answers +4500": (False, 4500), "3 answers": (True, 0), "3 answers +300": (True, 300), "3 answers +900": (True, 900),
    "3 answers +2100": (True, 2100), "3 answers +4500": (True, 4500)}
FINAL = "3 answers +4500"
CS = (0.003, 0.01, 0.03, 0.1, 0.3)  # as in scripts/linear_probe.py
SILICOSIS_WEIGHTS = [0, 1, 10, 50]  # how many ordinary films each silicosis film counts for; 0 = not used


def stored(name: str) -> dict:
    with np.load(FEATURE_DIR / f"{name}.npz", allow_pickle=False) as z:
        return dict(zip(z["paths"].tolist(), z["feats"]))


def answers(films: pd.DataFrame) -> np.ndarray:
    """The right answer for each film of the TB set."""
    return np.where(films.label == 1, TB, np.where(films.subgroup == "sick_but_no_tb", OTHER_DISEASE, HEALTHY))


def fit_regression(X, y, X_val, tb_val, weights=None, cs=CS):
    """The recipe of scripts/linear_probe.py; TB must be the highest label. Returns the scaler, the
    regression and the C that was chosen. Fitted in double precision: in single precision the cut-off
    depends on the number of processor threads."""
    X, X_val = X.astype(np.float64), X_val.astype(np.float64)
    scaler = StandardScaler().fit(X)
    scaler.scale_ = np.maximum(scaler.scale_, np.median(scaler.scale_))
    X, X_val = scaler.transform(X), scaler.transform(X_val)
    clf, best = LogisticRegression(class_weight="balanced", max_iter=3000, warm_start=True), (-1, None, None)
    for C in cs:
        clf.set_params(C=C).fit(X, y, weights)
        best = max(best, (roc_auc_score(tb_val, clf.predict_proba(X_val)[:, -1]), C, copy.deepcopy(clf)), key=lambda b: b[0])
    return scaler, best[2], best[1]


def fit(X, y, X_val, tb_val, weights=None, cs=CS):
    """Returns the function that gives each answer's probability (TB last), the cut-off for TB and the C that was chosen."""
    scaler, clf, C = fit_regression(X, y, X_val, tb_val, weights, cs)
    probs = lambda F: clf.predict_proba(scaler.transform(F.astype(np.float64)))
    return probs, find_threshold_for_target_sensitivity(tb_val, probs(X_val)[:, -1], 0.95), C


def score(name, probs, threshold, tests) -> pd.DataFrame:
    """One row for every test film. With three answers, a film that is not flagged as TB can be called other lung disease."""
    rows = []
    for group, F in tests.items():
        p = probs(F)
        flagged = p[:, -1] >= threshold
        other = (~flagged & (p[:, OTHER_DISEASE] > p[:, HEALTHY])).astype(float) if p.shape[1] == 3 else np.nan
        rows.append(pd.DataFrame({"model": name, "group": group, "film": np.arange(len(F)), "tb_probability": p[:, -1],
                                  "flagged_as_tb": flagged, "called_other_disease": other}))
    return pd.concat(rows)


def run(name, tb_set, rsna, val, tests, dust=None, dust_weight=np.nan, cs=CS) -> pd.DataFrame:
    """Train one of MODELS and score every test film. tb_set and rsna are (features, answers);
    dust holds features of dust-disease films to teach as "other lung disease"."""
    three, n = MODELS[name]
    parts = [(*tb_set, 1), (rsna[0][:n], rsna[1][:n], 1)]
    if dust_weight > 0:
        parts.append((dust, np.full(len(dust), OTHER_DISEASE), dust_weight))
    X, y = (np.concatenate([part[i] for part in parts]) for i in (0, 1))
    weights = np.concatenate([np.full(len(p[1]), float(p[2])) for p in parts])
    probs, threshold, C = fit(X, y if three else y == TB, *val, weights, cs)
    return score(name, probs, threshold, tests).assign(dust_weight=dust_weight, C=C)


def table(scores: pd.DataFrame, column: str) -> pd.DataFrame:
    """Mean of `column`: groups in rows, models in columns."""
    # Not unstack(sort=False): in pandas 2.3 it puts values in the wrong rows
    return scores.groupby(["group", "model"])[column].mean().unstack().reindex(
        index=scores.group.unique(), columns=scores.model.unique())


def no_tb(groups) -> list[str]:
    return [g for g in groups if not g.startswith("TB") and "with TB" not in g]


def auc(tb, other) -> float:
    return roc_auc_score(np.r_[np.ones(len(tb)), np.zeros(len(other))], np.r_[tb, other])


def auc_table(scores: pd.DataFrame) -> pd.DataFrame:
    """AUC of the outside hospitals' TB films against each group without TB, then inside each of those hospitals."""
    rows = {}
    for model, d in scores.groupby("model", sort=False):
        p = {g: x.tb_probability for g, x in d.groupby("group")}
        rows[model] = {g: auc(pd.concat([p[t] for t in OUTSIDE_TB]), p[g]) for g in no_tb(scores.group.unique())}
        for t in OUTSIDE_TB:
            if f"not {t}" in p:
                rows[model][f"inside {t.split(', ')[1]}"] = auc(p[t], p[f"not {t}"])
    return pd.DataFrame(rows)


def flagged_at_equal_tb(scores: pd.DataFrame) -> pd.DataFrame:
    """Share flagged as TB when every model's cut-off catches as many outside TB films as v2.1's does."""
    outside = scores[scores.group.isin(OUTSIDE_TB)]
    caught = int(outside.flagged_as_tb[outside.model == "v2.1"].sum())
    rows = {}
    for model, d in scores.groupby("model", sort=False):
        cut_off = d.tb_probability[d.group.isin(OUTSIDE_TB)].nlargest(caught).min()
        rows[model] = (d.tb_probability >= cut_off).groupby(d.group).mean().reindex(no_tb(scores.group.unique()))
    return pd.DataFrame(rows)


def change(scores: pd.DataFrame, group: str, new: str = FINAL, old: str = "v2.1") -> str:
    """Change in the share flagged as TB from `old` to `new`, with a 95% range over the group's films."""
    d = scores[scores.group == group].pivot(index="film", columns="model", values="flagged_as_tb").astype(float)
    diff = (d[new] - d[old]).to_numpy()
    boots = np.random.default_rng(0).choice(diff, (2000, len(diff))).mean(axis=1)
    return f"{diff.mean():+.1%} ({np.quantile(boots, .025):+.1%} to {np.quantile(boots, .975):+.1%})"


def report(scores: pd.DataFrame) -> None:
    dusty, scores = scores[scores.dust_weight.notna()], scores[scores.dust_weight.isna()]
    flagged = table(scores, "flagged_as_tb")
    flagged.insert(0, "films", scores.groupby("group").film.nunique())
    print("\nShare flagged as TB (2 or 3 answers; + RSNA films added to training):")
    print(flagged.round(3).to_string())
    print(f"\nChange from v2.1 to '{FINAL}' (95% range):")
    print("\n".join(f"  {g:32s} {change(scores, g)}" for g in flagged.index))
    print("\nShare flagged as TB when every model catches as many TB films at Montgomery and New Delhi as v2.1:")
    print(flagged_at_equal_tb(scores).round(3).to_string())
    print("\nAUC of TB films from Montgomery and New Delhi against each group:")
    print(auc_table(scores).round(3).to_string())
    print("\nShare not flagged as TB and called 'other lung disease':")
    print(table(scores, "called_other_disease").dropna(axis=1).round(3).to_string())
    print(f"\nShare flagged as TB when '{FINAL}' also learns silicosis and other dust disease as 'other lung disease'"
          "\n(tested on the source left out), by how many ordinary films each of those films counts for:")
    print(dusty.pivot_table(index="group", columns="dust_weight", values="flagged_as_tb").round(3).to_string())


def load(manifest: str, checks: str, workers: int) -> SimpleNamespace:
    """Features and answers of every film: the TB set's (tb_set, val), RSNA's training films (rsna),
    the test groups (tests), and all silicosis films with their table (dust_features, dust)."""
    features_of = lambda paths: film_features([str(p) for p in paths], "densenet224", workers)
    df = pd.read_csv(manifest)
    features, copies = stored(TAG), stored(f"{TAG}_down256")
    of = lambda d, store=features: np.stack([store[p] for p in d.filepath])
    train, val, test = (df[df.split == s] for s in ("train", "val", "test"))
    low = pd.concat([g.sample(LOWRES_COPIES, random_state=0) for _, g in train.groupby("label")])
    tb_set = np.concatenate([of(train), of(low, copies)]), np.concatenate([answers(train), answers(low)])

    # RSNA films, without any that show the same person as a TB-set film on the other side of the train/test line
    rsna = pd.DataFrame(rsna_train_films(rsna_table()))
    normal = pd.DataFrame(rsna_test_films(rsna_table()))
    normal = normal[(normal["class"] == "Normal") & (normal.age.astype(int) >= 15)].drop_duplicates("person")
    tb_thumbs = np.concatenate(Parallel(workers)(
        delayed(thumbnails)(part.tolist(), CACHE_DIR) for part in np.array_split(df.filepath.to_numpy(), workers)))

    def without_repeats(films: pd.DataFrame, folder: str, other_side: pd.Series) -> tuple[pd.DataFrame, np.ndarray]:
        F, thumbs = features_of(RAW_DIR / folder / f"{i}.png" for i in films.patientId)
        keep = best_matches(thumbs, tb_thumbs[other_side.to_numpy()])[0] < SAME_PERSON
        print(f"{folder}: {len(films)} films, {int((~keep).sum())} left out as repeats of TB-set films")
        return films[keep], F[keep]

    rsna, rsna_features = without_repeats(rsna, "rsna_train", df.split != "train")
    normal_features = without_repeats(normal, "rsna_sample", df.split == "train")[1]

    # The films that the two checks counted: one per patient, each picture once
    read = lambda name: pd.read_csv(Path(checks) / name, keep_default_na=False).query("same_as == ''")
    others, dust = read("covid_pneumonia_check.csv"), read("silicosis_check.csv")
    F, D = features_of(Path(p) for p in others.file)[0], features_of(FILMS / p for p in dust.file)[0]
    outside = {name: pd.read_csv(path) for name, path in EXTERNAL_SETS.items()}
    tests = {"pneumonia, RSNA": F[others.group == "pneumonia"], "other abnormality, RSNA": F[others.group == "other abnormality"],
             "COVID-19, journals": F[others.source == "covidchest"], "COVID-19, Arkansas": F[others.source == "covid_ar"],
             "silicosis": D[dust.group.isin(SILICOSIS)],
             "normal, RSNA": normal_features, "normal, RSNA (TB set's copies)": of(test[test.source == "kaggle_rsna"]),
             "healthy, TBX11K": of(test[test.subgroup == "healthy"]), "sick but not TB, TBX11K": of(test[test.subgroup == "sick_but_no_tb"]),
             **{f"not TB, {k}": of(d[d.label == 0]) for k, d in outside.items() if k != "pakistan"},  # those are too small: 256 px
             "TB, internal test": of(test[test.label == 1]), **{f"TB, {k}": of(d[d.label == 1]) for k, d in outside.items()},
             "silicosis with TB": D[dust.group == "silicosis_and_tb"]}
    return SimpleNamespace(tb_set=tb_set, val=(of(val), answers(val)), tests=tests, dust=dust, dust_features=D,
                           rsna=(rsna_features, np.where(rsna["class"] == "Normal", HEALTHY, OTHER_DISEASE)))


def app_model():
    """The app's own TB model on stored features: its probabilities (TB last) and its cut-off."""
    model, config = load_model_and_config(torch.device("cpu"))
    if network_id(model) != network_id(build_model(TAG)):
        sys.exit("The app's TB model does not use the network that made the stored features, so it cannot score them.")
    return lambda F: torch.softmax(model.classifier(torch.from_numpy(F)), 1).detach().numpy(), config["triage_threshold"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_v2.csv")
    ap.add_argument("--checks", default="outputs/research", help="folder with the results of the two checks above")
    ap.add_argument("--out", default="outputs/research/other_lung_disease_trial.csv")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--report-only", action="store_true", help="print the tables from the scores saved by an earlier run")
    args = ap.parse_args()
    if args.report_only:
        return report(pd.read_csv(args.out))

    data = load(args.manifest, args.checks, args.workers)
    val, dust = (data.val[0], data.val[1] == TB), data.dust
    scores = pd.concat([score("v2.1", *app_model(), data.tests), *Parallel(args.workers)(
        delayed(run)(m, data.tb_set, data.rsna, val, data.tests) for m in MODELS)])

    # Teach the silicosis films as well, leaving out one source at a time
    teach = dust.group.isin([*SILICOSIS, "silicosis_plus_other", "other_dust_disease"])
    tb_groups = {g: F for g, F in data.tests.items() if g.startswith("TB")}

    def left_out(source: str) -> dict:
        groups = {"silicosis": SILICOSIS, "silicosis with TB": ["silicosis_and_tb"]}
        films = {g: data.dust_features[(dust.source == source) & dust.group.isin(k)] for g, k in groups.items()}
        return {**{g: F for g, F in films.items() if len(F)}, **tb_groups}

    C = scores.C[scores.model == FINAL].unique()
    dusty = pd.concat(Parallel(args.workers)(
        delayed(run)(FINAL, data.tb_set, data.rsna, val, left_out(s), data.dust_features[(dust.source != s) & teach], w, C)
        for s in dust.source.unique() for w in SILICOSIS_WEIGHTS))

    scores = pd.concat([scores, dusty.assign(model=f"{FINAL} + silicosis")])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out, index=False)
    report(scores)


if __name__ == "__main__":
    main()
