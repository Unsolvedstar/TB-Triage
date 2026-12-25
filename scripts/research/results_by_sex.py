"""
Check: does the TB model treat women and men alike, and younger and older people?

Splits a model's results by the sex and age recorded with the films, and by X-ray view (PA:
standing, AP: at the bedside). Of the test sets, only Montgomery's (with and without TB) and RSNA's
record both. RSNA has no TB films, so it only shows false alarms. It uses every RSNA film downloaded
for the earlier experiments, one per person aged 15 or over.

v3 learned from RSNA's sick films. So RSNA's films are scored by its recipe trained without that
hospital, with the cut-off that the other hospitals set (unseen_hospital.py). For v2.1, the people
whose normal film it was trained on are left out. All scores come from stored results, so this takes
about a minute.

    python scripts/download_pneumonia_covid_data.py rsna_sample rsna_train
    python scripts/rad_dino_probe.py features
    python scripts/research/results_by_sex.py              # v3
    python scripts/research/other_lung_disease_trial.py    # stores the RSNA films' features for v2.1
    python scripts/research/results_by_sex.py --model v2.1
"""
import argparse
import json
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
from rad_dino_probe import make_features
from silicosis_check import flag_rate
from silicosis_pilot import FEATURES
from src.preprocess_cache import CACHE_DIR
from unseen_hospital import films as tb_set_films, leave_one_out, part_recipe

MODELS = {"v2.1": ("outputs/eval/cxr_probe_lowres_probs.csv", "models/config_v2.1.json"),  # Montgomery's scores and the cut-off
          "v3": ("outputs/eval/rad_dino_probs.csv", "models/candidates/rad_dino/config.json")}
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


def rsna_people() -> pd.DataFrame:
    """RSNA's downloaded films, one per person: file, group, view, sex, age, download."""
    table = rsna_table()
    films = pd.DataFrame([{**r, "download": folder, "file": str(RAW_DIR / folder / f"{r['patientId']}.png")}
                          for folder, part in (("rsna_sample", rsna_test_films(table)), ("rsna_train", rsna_train_films(table)))
                          for r in part]).astype({"age": int})
    films = films[(films.age >= 15) & films.file.map(lambda f: Path(f).exists())].drop_duplicates("person")
    return films.assign(group=films["class"].map(RSNA_GROUPS)).rename(columns={"position": "view"})[
        ["file", "group", "view", "sex", "age", "download"]].reset_index(drop=True)


def flagged_by_v21(people: pd.DataFrame, manifest: str) -> pd.DataFrame:
    with np.load(FEATURES / "silicosis_pilot_densenet224.npz", allow_pickle=False) as z:
        stored = {str(Path(k.rsplit("|", 1)[0])): i for i, k in enumerate(z["films"].tolist())}
        features, thumbs = z["features"], z["thumbs"]
    people = people[people.file.isin(stored)]
    rows = people.file.map(stored).to_numpy()
    trained_on = pd.read_csv(manifest).query("split == 'train' and source == 'kaggle_rsna'").filepath
    seen = best_matches(thumbs[rows], thumbnails(trained_on.tolist(), CACHE_DIR))[0] >= SAME_PERSON
    print(f"RSNA: {len(people)} people, {int(seen.sum())} left out because the TB model was trained on their film")
    tb_probability, threshold = app_model()
    return people.assign(flagged=tb_probability(features[rows])[:, -1] >= threshold)[~seen]


def flagged_by_v3(people: pd.DataFrame) -> pd.DataFrame:
    make_features(people.file)
    known = tb_set_films()
    films = pd.concat([known[known.site != "pakistan"], pd.DataFrame({"filepath": people.file, "label": 0, "site": "rsna"})])
    films, cut_offs = films.drop_duplicates("filepath"), {}
    _, scores = leave_one_out(films, part_recipe(films, 0.95, cut_offs), sites=("rsna",))["rsna"]
    scores = dict(zip(films.filepath[films.site == "rsna"], scores))
    print(f"RSNA: {len(people)} people, cut-off {cut_offs['rsna']:.3f} from the other hospitals")
    return people.assign(flagged=[scores[f] >= cut_offs["rsna"] for f in people.file])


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
    ap.add_argument("--model", choices=MODELS, default="v3")
    ap.add_argument("--manifest", default="data/processed/manifest_v2.csv", help="the films that v2.1 was trained on")
    ap.add_argument("--out", help="default: outputs/research/results_by_sex_<model>.csv")
    args = ap.parse_args()

    probs, config = MODELS[args.model]
    threshold = json.loads(Path(config).read_text())["triage_threshold"]
    people = rsna_people()
    films = pd.concat([montgomery(probs, threshold), flagged_by_v21(people, args.manifest) if args.model == "v2.1" else flagged_by_v3(people)])
    films["age_group"] = np.where(films.age >= 50, "50 or older", "under 50")
    no_tb = films[films.group.isin(RSNA_GROUPS.values())]
    parts = [*films.groupby("group", sort=False), ("all without TB, RSNA", no_tb)]
    rows = [{"group": g, "split_by": by, "people": who, **flag_rate(d)}
            for by in ("sex", "age_group", "view") for g, part in parts for who, d in part.groupby(by)]
    out = Path(args.out or f"outputs/research/results_by_sex_{args.model}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)

    print(f"\nFlagged as TB by {args.model}:")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\nOdds of a flag, women against men, among films of the same diagnosis and view:")
    for name, part in parts:
        ratio, p = women_against_men(part, ["group", "view"])
        print(f"  {name:26s} {ratio:5.2f}   p = {p:.4f}")
    ratio, p = women_against_men(no_tb, ["group", "view", "download"])
    print(f"  {'the two downloads apart':26s} {ratio:5.2f}   p = {p:.4f}")


if __name__ == "__main__":
    main()
