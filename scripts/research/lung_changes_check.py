"""
The app's second check next to the TB model: does the film show lung changes, or look healthy?

The TB model marks films that look like TB, but a film can be ill in other ways. Teaching v2.1
itself about other lung diseases made it miss real TB (other_lung_disease_trial.py). So a second
classifier on the same image features separates films with any lung disease, TB included, from
healthy ones. The app shows its label only on films that the TB model does not flag, so no film
loses its TB flag (src/lung_changes.py).

It trains on the TB model's own training films, on RAD-DINO's features of the whole film. The
cut-off labels 10% of the healthy validation films. v2.1's version of this check also needed
sharpened copies of its training films: without them it called most healthy films "lung changes"
once they were sharpened, as many digital machines do. The last table shows whether this one does.

Nobody in the RSNA test films is in the training films, but they come from the same hospital.
COVID-19, silicosis and the outside hospitals are the fair tests.

    python scripts/rad_dino_probe.py features
    python scripts/research/covid_pneumonia_check.py        # these two list the test films
    python scripts/research/silicosis_check.py
    python scripts/research/lung_changes_check.py
    python scripts/research/lung_changes_check.py --save    # and puts it in the app
"""
import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from check_split_overlap import best_matches, thumbnails
from download_pneumonia_covid_data import RAW_DIR, rsna_table, rsna_test_films
from rad_dino_probe import FILM_SETS, stored_films, tb_log_odds
from sharpness_stress import save_versions, stress_films
from silicosis_check import FILMS
from src.infer import load_model_and_config
from src.lung_changes import CHECK_PATH, changes_score, network_id, save_check
from src.preprocess_cache import CACHE_DIR, build_cache
from src.train import EXTERNAL_SETS

warnings.filterwarnings("ignore", message=".*was deprecated in version 1.10.*", category=FutureWarning)

HEALTHY = ("healthy", "normal")
HEALTHY_LABELLED = 0.10
CS = (1e-5, 1e-4, 1e-3, 1e-2)  # regularisation, the strongest first
SAME_PERSON = 0.92  # thumbnail correlation, as in scripts/check_split_overlap.py
GROUPS = {  # what covid_pneumonia_check.py and silicosis_check.py call the films: what they are called here
    ("rsna", "pneumonia"): "pneumonia, RSNA", ("rsna", "other abnormality"): "other abnormality, RSNA",
    ("covidchest", "covid"): "COVID-19, journals", ("covid_ar", "covid"): "COVID-19, Arkansas"}
DUST = {"silicosis": "silicosis", "silicosis_pattern": "silicosis", "silicosis_and_tb": "silicosis with TB"}
TB_SET = {"healthy": "healthy, TBX11K", "sick_but_no_tb": "sick but not TB, TBX11K", "tb": "TB, internal test"}
PAIRS = {  # what the AUC compares, inside one hospital where possible
    "Montgomery: TB, not TB": ("TB, montgomery", "not TB, montgomery"), "New Delhi: TB, not TB": ("TB, india_dadb", "not TB, india_dadb"),
    "RSNA: pneumonia, normal": ("pneumonia, RSNA", "normal, RSNA"), "TBX11K: sick but not TB, healthy": ("sick but not TB, TBX11K", "healthy, TBX11K"),
    "TB (internal test), sick but not TB (TBX11K)": ("TB, internal test", "sick but not TB, TBX11K")}


def second_check(X, changes, X_val, changes_val) -> dict:
    """Learns "lung changes" or "healthy". Returns the check in the form the app uses (src/lung_changes.py).
    Among settings within 0.005 of the best validation AUC, the strongest regularisation wins."""
    X, X_val = X.astype(np.float64), X_val.astype(np.float64)
    mean, sd = X.mean(0), X.std(0)
    sd = np.maximum(sd, np.median(sd))
    fits = [LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit((X - mean) / sd, changes) for C in CS]
    aucs = np.array([roc_auc_score(changes_val, f.decision_function((X_val - mean) / sd)) for f in fits])
    best = np.argmax(aucs >= aucs.max() - 0.005)
    print(f"validation AUC {aucs.round(4)} at C = {CS}; {CS[best]} taken")
    weights = fits[best].coef_[0] / sd  # for the features as they are
    check = {"weights": weights, "intercept": fits[best].intercept_[0] - weights @ mean}
    return {**check, "cut_off": np.quantile(changes_score(X_val[~changes_val], check), 1 - HEALTHY_LABELLED)}


def rsna_normal_films(trained_on: pd.Series) -> list[str]:
    """RSNA's normal test films: adults, one per person, without anyone whose film the TB model was trained on."""
    films = pd.DataFrame(rsna_test_films(rsna_table()))
    films = films[(films["class"] == "Normal") & (films.age.astype(int) >= 15)].drop_duplicates("person")
    paths = [str(RAW_DIR / "rsna_sample" / f"{i}.png") for i in films.patientId]
    build_cache(paths, CACHE_DIR)
    seen = best_matches(thumbnails(paths, CACHE_DIR), thumbnails(trained_on.tolist(), CACHE_DIR))[0] >= SAME_PERSON
    print(f"RSNA's normal test films: {len(paths)}, {int(seen.sum())} left out because the TB model was trained on that person's film")
    return [p for p, s in zip(paths, seen) if not s]


def list_test_films(films: pd.DataFrame, checks: Path) -> pd.DataFrame:
    """group and filepath of every test film. films: the TB set's table."""
    read = lambda name: pd.read_csv(checks / name, keep_default_na=False).query("same_as == ''")
    others, dust, test = read("covid_pneumonia_check.csv"), read("silicosis_check.csv"), films[films.split == "test"]
    trained_on = films[(films.split == "train") & (films.source != "rsna")]  # RSNA's own training films show nobody from its test films
    parts = [pd.DataFrame({"group": [GROUPS.get(k) for k in zip(others.source, others.group)], "filepath": others.file}),
             pd.DataFrame({"group": dust.group.map(DUST), "filepath": [FILMS / f for f in dust.file]}),
             pd.DataFrame({"group": "normal, RSNA", "filepath": rsna_normal_films(trained_on.filepath)}),
             pd.DataFrame({"group": np.where(test.source == "kaggle_rsna", "normal, RSNA (TB set's copies)", test.subgroup.map(TB_SET)),
                           "filepath": test.filepath})]
    for name, path in EXTERNAL_SETS.items():
        d = pd.read_csv(path)
        d = d[(d.label == 1) | (name != "pakistan")]  # Pakistan's films without TB are too small: 256 px
        parts.append(pd.DataFrame({"group": np.where(d.label == 1, f"TB, {name}", f"not TB, {name}"), "filepath": d.filepath}))
    out = pd.concat(parts, ignore_index=True).dropna()
    return out.assign(filepath=[str(Path(p)) for p in out.filepath])


def run(check: dict, films: pd.DataFrame, features: np.ndarray, tb_probability: np.ndarray, tb_cut_off: float) -> pd.DataFrame:
    """What the TB model and the second check say about every test film."""
    changes = changes_score(features, check)
    return films.assign(tb_probability=tb_probability, flagged_as_tb=tb_probability >= tb_cut_off,
                        changes_score=changes, lung_changes=changes >= check["cut_off"])


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    """For each group: films flagged as TB, and what the second check says about the rest."""
    rows = []
    for group, d in scores.groupby("group", sort=False):
        rest = d[~d.flagged_as_tb]
        k, n = int(rest.lung_changes.sum()), len(rest)
        low, high = binomtest(k, n).proportion_ci(method="wilson") if n else (np.nan, np.nan)
        rows.append({"group": group, "films": len(d), "flagged_as_tb": d.flagged_as_tb.mean(), "not_flagged": n,
                     "labelled": k, "share": k / n if n else np.nan, "ci95_low": low, "ci95_high": high,
                     "flagged_or_labelled": (d.flagged_as_tb | d.lung_changes).mean()})
    return pd.DataFrame(rows)


def on_altered_films(check: dict, manifest: str) -> pd.DataFrame:
    """Share of sharpness_stress.py's validation films (TBX11K) that the check calls "lung changes" after a change of look only."""
    films = save_versions(stress_films(manifest, 400))
    store = stored_films(films.file)
    changes = dict(zip(store.paths, changes_score(store.film_features(), check) >= check["cut_off"]))
    return films.assign(changes=films.file.map(changes)).groupby(["version", "subgroup"], sort=False).changes.mean().unstack()


def auc_with_range(d: pd.DataFrame, column: str, positive: str, negative: str) -> str:
    p, q = (d[column][d.group == g].to_numpy() for g in (positive, negative))
    auc = lambda a, b: roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])
    rng = np.random.default_rng(0)
    boots = [auc(rng.choice(p, len(p)), rng.choice(q, len(q))) for _ in range(500)]
    return f"{auc(p, q):.3f} ({np.quantile(boots, .025):.2f}-{np.quantile(boots, .975):.2f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=FILM_SETS[0], help="the films that the TB model was trained on")
    ap.add_argument("--checks", default="outputs/research", type=Path,
                    help="folder with the results of silicosis_check and covid_pneumonia_check")
    ap.add_argument("--out", default="outputs/research/lung_changes_check_v3.csv")
    ap.add_argument("--save", action="store_true", help=f"write the check to {CHECK_PATH.as_posix()} for the app")
    args = ap.parse_args()

    films = pd.read_csv(args.manifest)
    train, val = (films[films.split == s] for s in ("train", "val"))
    features = dict(zip(*(lambda s: (s.paths, s.film_features()))(stored_films([*train.filepath, *val.filepath]))))
    of = lambda d: (np.stack([features[p] for p in d.filepath]), ~d.subgroup.isin(HEALTHY).to_numpy())
    check = second_check(*of(train), *of(val))

    model, config = load_model_and_config(torch.device("cpu"))
    tests = list_test_films(films, args.checks)
    store = stored_films(tests.filepath)
    tests = tests.set_index("filepath").loc[store.paths].reset_index()
    scores = run(check, tests, store.film_features(), expit(tb_log_odds(store, model)), config["triage_threshold"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out, index=False)

    table = summarise(scores)
    print(f"\nFilms that the TB model ({config.get('version', config['architecture'])}) does not flag, and the share labelled 'lung changes'")
    print(table.round(3).to_string(index=False))
    print("\nShare of validation films called 'lung changes' when only their sharpness or size changes:")
    print(on_altered_films(check, args.manifest).round(3).to_string())
    print("\nAUC (95% range):")
    print(pd.DataFrame({name: {"TB score": auc_with_range(scores, "tb_probability", *pair),
                               "second check": auc_with_range(scores, "changes_score", *pair)} for name, pair in PAIRS.items()}).T.to_string())

    if args.save:
        save_check({"network": network_id(model), "tb_model": config["version"], "trained_on": f"the TB model's {len(train):,} training films",
                    "results": [{"group": r.group, "films": r.films, "flagged": r.films - r.not_flagged, "labelled": r.labelled}
                                for r in table.itertuples()], **check})
        print(f"\nSaved {CHECK_PATH}. Restart the backend to use it.")


if __name__ == "__main__":
    main()
