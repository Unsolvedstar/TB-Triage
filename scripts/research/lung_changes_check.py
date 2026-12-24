"""
The app's second check next to the TB model: does the film show lung changes, or look healthy?

Teaching the TB model itself about other lung diseases made it miss real TB
(other_lung_disease_trial.py). This leaves the app's TB model (v2.1) as it is. A second
classifier on the same image features separates films with any lung disease, TB included, from
healthy ones. The app shows its label only on films that the TB model does not flag, so no film
loses its TB flag (src/lung_changes.py).

It trains on the TB set and its low-resolution copies, then also on RSNA's films, then also on
sharpened copies of TB-set films. Without those copies it calls most healthy films "lung changes"
once they are sharpened, as many digital machines do. The cut-off labels 10% of the healthy
validation films. Nobody in the RSNA test films is in the RSNA training films, but they come from
the same hospital and the encoder was pre-trained partly on them. COVID-19 and the outside
hospitals are the fair tests.

    python scripts/linear_probe.py --lowres-copies 1000 --sharp-copies 1000    # makes the copies
    python scripts/research/sharpness_stress.py                                # sharpened test films
    python scripts/research/lung_changes_check.py           # also needs what other_lung_disease_trial.py needs
    python scripts/research/lung_changes_check.py --save    # and puts the last version in the app
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from scipy.stats import binomtest

from other_lung_disease_trial import HEALTHY, LOWRES_COPIES, TAG, answers, app_model, auc, fit_regression, load, stored  # first: it adds the paths
from linear_probe import COPIES
from src.infer import load_model_and_config
from src.lung_changes import CHECK_PATH, changes_score, network_id, save_check

HEALTHY_LABELLED = 0.10
SHARP_COPIES = 1000  # per class (TB, not TB), like LOWRES_COPIES
VERSIONS = {"TB set": [], "TB set + RSNA": ["rsna"], "TB set + RSNA + sharpened copies": ["rsna", "sharpened"]}  # what each adds to the TB set
IN_APP = "TB set + RSNA + sharpened copies"
PAIRS = {  # what the AUC compares, inside one hospital where possible
    "Montgomery: TB, not TB": ("TB, montgomery", "not TB, montgomery"), "New Delhi: TB, not TB": ("TB, india_dadb", "not TB, india_dadb"),
    "RSNA: pneumonia, normal": ("pneumonia, RSNA", "normal, RSNA"), "TBX11K: sick but not TB, healthy": ("sick but not TB, TBX11K", "healthy, TBX11K"),
    "TB (internal test), sick but not TB (TBX11K)": ("TB, internal test", "sick but not TB, TBX11K")}


def sharpened_copies(manifest: str) -> tuple[np.ndarray, np.ndarray]:
    """Features and answers of the sharpened copies of training films that scripts/linear_probe.py --sharp-copies made."""
    suffix, _, seed = COPIES["sharp"]
    train = pd.read_csv(manifest).query("split == 'train'")
    films, store = pd.concat([g.sample(SHARP_COPIES, random_state=seed) for _, g in train.groupby("label")]), stored(f"{TAG}_{suffix}")
    return np.stack([store[p] for p in films.filepath]), answers(films)


def second_check(X, y, X_val, y_val) -> dict:
    """Learns "lung changes" or "healthy" from films' answers. Returns the check in the form the app uses (src/lung_changes.py)."""
    scaler, clf, _ = fit_regression(X, y != HEALTHY, X_val, y_val != HEALTHY)
    weights = clf.coef_[0] / scaler.scale_  # for the features as they are, without the scaler
    check = {"weights": weights, "intercept": clf.intercept_[0] - weights @ scaler.mean_}
    return {**check, "cut_off": np.quantile(changes_score(X_val[y_val == HEALTHY], check), 1 - HEALTHY_LABELLED)}


def run(name, check, tests, tb_model) -> pd.DataFrame:
    """One row for every test film: what the TB model and the second check say about it."""
    tb_probs, tb_cut_off = tb_model
    rows = []
    for group, F in tests.items():
        tb, c = tb_probs(F)[:, -1], changes_score(F, check)
        rows.append(pd.DataFrame({"version": name, "group": group, "film": np.arange(len(F)), "tb_probability": tb,
                                  "flagged_as_tb": tb >= tb_cut_off, "changes_score": c, "lung_changes": c >= check["cut_off"]}))
    return pd.concat(rows)


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    """For each group: films flagged as TB, and what the second check says about the rest."""
    rows = []
    for (version, group), d in scores.groupby(["version", "group"], sort=False):
        rest = d[~d.flagged_as_tb]
        k, n = int(rest.lung_changes.sum()), len(rest)
        low, high = binomtest(k, n).proportion_ci(method="wilson") if n else (np.nan, np.nan)
        rows.append({"version": version, "group": group, "films": len(d), "flagged_as_tb": d.flagged_as_tb.mean(), "not_flagged": n,
                     "labelled": k, "share": k / n if n else np.nan, "ci95_low": low, "ci95_high": high,
                     "flagged_or_labelled": (d.flagged_as_tb | d.lung_changes).mean()})
    return pd.DataFrame(rows)


def on_altered_films(checks: dict, manifest: str, features: Path) -> pd.DataFrame:
    """Share of sharpness_stress.py's validation films (TBX11K) that each check calls "lung changes" after a change of look only."""
    with np.load(features, allow_pickle=False) as z:
        kind = pd.read_csv(manifest).set_index("filepath").subgroup.reindex(z["filepaths"]).to_numpy()
        looks = {k.split("|")[1]: z[k] for k in z.files if k.startswith("feat|")}
    return pd.DataFrame({(look, group): {name: (changes_score(F[kind == group], c) >= c["cut_off"]).mean() for name, c in checks.items()}
                         for look, F in looks.items() for group in ("healthy", "sick_but_no_tb")}).T


def auc_with_range(d: pd.DataFrame, column: str, positive: str, negative: str) -> str:
    p, q = (d[column][d.group == g].to_numpy() for g in (positive, negative))
    rng = np.random.default_rng(0)
    boots = [auc(rng.choice(p, len(p)), rng.choice(q, len(q))) for _ in range(500)]
    return f"{auc(p, q):.3f} ({np.quantile(boots, .025):.2f}-{np.quantile(boots, .975):.2f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_v2.csv")
    ap.add_argument("--checks", default="outputs/research", help="folder with the results of silicosis_check, covid_pneumonia_check and sharpness_stress")
    ap.add_argument("--out", default="outputs/research/lung_changes_check.csv")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--save", action="store_true", help=f"write the version trained on the {IN_APP} to {CHECK_PATH.as_posix()} for the app")
    args = ap.parse_args()

    data = load(args.manifest, args.checks, args.workers)
    extra = {"rsna": data.rsna, "sharpened": sharpened_copies(args.manifest)}
    films = {name: [np.concatenate(parts) for parts in zip(data.tb_set, *(extra[e] for e in added))] for name, added in VERSIONS.items()}
    checks = dict(zip(films, Parallel(args.workers, prefer="threads")(delayed(second_check)(*f, *data.val) for f in films.values())))
    scores = pd.concat(run(name, check, data.tests, app_model()) for name, check in checks.items())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out, index=False)

    table = summarise(scores)
    for version in VERSIONS:
        print(f"\nTrained on the {version}: films v2.1 does not flag as TB, and the share labelled 'lung changes'")
        print(table[table.version == version].drop(columns="version").round(3).to_string(index=False))
    print("\nShare of validation films called 'lung changes' when only their sharpness or size changes:")
    print(on_altered_films(checks, args.manifest, Path(args.checks) / "sharpness_stress_features.npz").round(3).to_string())
    print("\nAUC (95% range):")
    print(pd.DataFrame({name: {"v2.1's TB score": auc_with_range(scores[scores.version == "TB set"], "tb_probability", *pair),
                               **{f"second check, {v}": auc_with_range(scores[scores.version == v], "changes_score", *pair) for v in VERSIONS}}
                        for name, pair in PAIRS.items()}).T.to_string())

    if args.save:
        model, config = load_model_and_config(torch.device("cpu"))
        rows = table[table.version == IN_APP].itertuples()
        save_check({"network": network_id(model), "tb_model": config["version"],
                    "trained_on": {"tb_set": len(data.tb_set[1]) - 2 * LOWRES_COPIES, "lowres_copies": 2 * LOWRES_COPIES,
                                   "sharpened_copies": 2 * SHARP_COPIES, "rsna": len(data.rsna[1])},
                    "results": [{"group": r.group, "films": r.films, "flagged": r.films - r.not_flagged, "labelled": r.labelled} for r in rows],
                    **checks[IN_APP]})
        print(f"\nSaved {CHECK_PATH}. Restart the backend to use it.")


if __name__ == "__main__":
    main()
