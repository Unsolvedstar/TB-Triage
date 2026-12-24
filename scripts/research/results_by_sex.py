"""
Check: does the TB model treat women and men alike, and younger and older people?

Splits the results of the app's model (v2.1) by the sex and age recorded with the films, and by
X-ray view (PA: standing, AP: at the bedside). Of the test sets, only Montgomery's (with and
without TB) and RSNA's record both. RSNA has no TB films, so it only shows false alarms. It uses
every RSNA film downloaded for the earlier experiments, one per person aged 15 or over, without
people whose normal film the TB model was trained on. All scores come from stored results, so it
runs in under a minute.

    python scripts/download_pneumonia_covid_data.py rsna_sample rsna_train
    python scripts/research/other_lung_disease_trial.py    # stores the RSNA films' features
    python scripts/research/results_by_sex.py
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np
import pandas as pd
from scipy.stats import chi2

from check_split_overlap import best_matches, thumbnails
from download_pneumonia_covid_data import RAW_DIR, rsna_table, rsna_test_films, rsna_train_films
from other_lung_disease_trial import SAME_PERSON, app_model
from silicosis_check import flag_rate
from silicosis_pilot import FEATURES
from src.preprocess_cache import CACHE_DIR

RSNA_GROUPS = {"Normal": "normal, RSNA", "Lung Opacity": "pneumonia, RSNA",
               "No Lung Opacity / Not Normal": "other abnormality, RSNA"}


def read_montgomery_note(text: str) -> tuple[str, int]:
    """Sex and age in years from one of Montgomery's clinical readings."""
    return re.search(r"Sex:\s*(\w)", text).group(1), int(re.search(r"Age:\s*(\d+)Y", text).group(1))


def montgomery(probs: str, threshold: float) -> pd.DataFrame:
    films = pd.read_csv(probs).query("set == 'montgomery'")
    notes = [Path(f).parent.parent / "ClinicalReadings" / f"{Path(f).stem}.txt" for f in films.filepath]
    sex, age = zip(*(read_montgomery_note(n.read_text(errors="replace")) for n in notes))
    return pd.DataFrame({"group": np.where(films.label == 1, "TB, Montgomery", "no TB, Montgomery"), "view": "PA",
                         "sex": sex, "age": age, "flagged": films.prob.to_numpy() >= threshold})


def rsna(manifest: str, tb_probability, threshold: float) -> pd.DataFrame:
    with np.load(FEATURES / "silicosis_pilot_densenet224.npz", allow_pickle=False) as z:
        stored = {Path(k.rsplit("|", 1)[0]).as_posix(): i for i, k in enumerate(z["films"].tolist())}
        features, thumbs = z["features"], z["thumbs"]
    table = rsna_table()
    films = pd.DataFrame([{**r, "download": folder, "file": (RAW_DIR / folder / f"{r['patientId']}.png").as_posix()}
                          for folder, part in (("rsna_sample", rsna_test_films(table)), ("rsna_train", rsna_train_films(table)))
                          for r in part]).astype({"age": int})
    films = films[(films.age >= 15) & films.file.isin(stored)].drop_duplicates("person")
    rows = films.file.map(stored).to_numpy()
    trained_on = pd.read_csv(manifest).query("split == 'train' and source == 'kaggle_rsna'").filepath
    seen = best_matches(thumbs[rows], thumbnails(trained_on.tolist(), CACHE_DIR))[0] >= SAME_PERSON
    print(f"RSNA: {len(films)} people, {int(seen.sum())} left out because the TB model was trained on their film")
    return pd.DataFrame({"group": films["class"].map(RSNA_GROUPS).to_numpy(), "view": films.position.to_numpy(),
                         "sex": films.sex.to_numpy(), "age": films.age.to_numpy(), "download": films.download.to_numpy(),
                         "flagged": tb_probability(features[rows])[:, -1] >= threshold})[~seen]


def women_against_men(films: pd.DataFrame, strata: list[str]) -> tuple[float, float]:
    """Odds of a flag for women divided by those for men, comparing only films that agree on
    `strata`, and the p-value (Cochran-Mantel-Haenszel, with continuity correction)."""
    top = bottom = extra = variance = 0.0
    for _, part in films.groupby(strata):
        women, men = part.flagged[part.sex == "F"], part.flagged[part.sex == "M"]
        n, flagged = len(women) + len(men), int(women.sum() + men.sum())
        if women.empty or men.empty:
            continue
        top += women.sum() * (len(men) - men.sum()) / n
        bottom += men.sum() * (len(women) - women.sum()) / n
        extra += women.sum() - len(women) * flagged / n
        variance += len(women) * len(men) * flagged * (n - flagged) / (n * n * (n - 1))
    return top / bottom, float(chi2.sf((abs(extra) - 0.5) ** 2 / variance, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", default="outputs/eval/cxr_probe_lowres_probs.csv", help="v2.1's score for each test film")
    ap.add_argument("--manifest", default="data/processed/manifest_v2.csv")
    ap.add_argument("--out", default="outputs/research/results_by_sex.csv")
    args = ap.parse_args()

    tb_probability, threshold = app_model()
    films = pd.concat([montgomery(args.probs, threshold), rsna(args.manifest, tb_probability, threshold)])
    films["age_group"] = np.where(films.age >= 50, "50 or older", "under 50")
    no_tb = films[films.group.isin(RSNA_GROUPS.values())]
    parts = [*films.groupby("group", sort=False), ("all without TB, RSNA", no_tb)]
    rows = [{"group": g, "split_by": by, "people": who, **flag_rate(d)}
            for by in ("sex", "age_group", "view") for g, part in parts for who, d in part.groupby(by)]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)

    print(f"\nFlagged as TB at {threshold:.3f} or above:")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\nOdds of a flag, women against men, among films of the same diagnosis and view:")
    for name, part in parts:
        ratio, p = women_against_men(part, ["group", "view"])
        print(f"  {name:26s} {ratio:5.2f}   p = {p:.4f}")
    ratio, p = women_against_men(no_tb, ["group", "view", "download"])
    print(f"  {'the two downloads apart':26s} {ratio:5.2f}   p = {p:.4f}")


if __name__ == "__main__":
    main()
