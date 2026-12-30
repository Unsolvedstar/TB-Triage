"""
What does a site's own threshold bring, and is the rule that suggests it safe?

The app suggests a threshold from the films a site has confirmed (src/recalibrate.py). Here the app's
own function does that at five hospitals the model had not seen: each is left out of training in turn,
as in unseen_hospital.py, and the others set the threshold it starts with. A hospital's films stand
for its patients. Each new threshold is judged on all of them.

  * fair:  a random sample of the hospital's TB films and other films is confirmed.
  * worst: only flagged patients are ever confirmed as TB, five at a time, and somebody accepts every
           suggestion at once.

"before" is the rule the app used until 30 December 2026: the highest threshold that finds the aim
among the confirmed films themselves.

    python scripts/rad_dino_probe.py features    # RAD-DINO features
    python scripts/research/site_threshold.py    # then about 4 minutes
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "research")]

import numpy as np
import pandas as pd
from scipy.special import expit

from src.recalibrate import AIMS, model_threshold, recalibrate_threshold, tb_films_needed
from src.train import find_threshold_for_target_sensitivity
from unseen_hospital import films, leave_one_out, part_recipe

OUT = "outputs/research/site_threshold.csv"
STORED_SCORES = "outputs/eval/rad_dino_probs.csv"  # the model in the app, at the two outside hospitals
RULES = {"before": lambda y, p, start, aim: find_threshold_for_target_sensitivity(y, p, aim),
         "now": lambda y, p, start, aim: recalibrate_threshold(y, p, start, aim)["threshold"]}


def left_out() -> dict:
    """{hospital: (scores of its TB films, scores of its other films, {aim: threshold it starts with})}. The rule
    works on log-odds, so their scale does not matter."""
    df, own = films().drop_duplicates("filepath"), {}
    df = df[df.site != "pakistan"]
    scores = leave_one_out(df, part_recipe(df, AIMS, own))
    return {h: (expit(s[y == 1]), expit(s[y == 0]), {a: expit(c) for a, c in own[h].items()}) for h, (y, s) in scores.items()}


def in_the_app() -> dict:
    """The same for the model in the app."""
    stored, config = pd.read_csv(STORED_SCORES), json.loads(Path("models/config.json").read_text())
    own = {a: model_threshold(config, a) for a in AIMS}
    return {h: (d.prob[d.label == 1].to_numpy(), d.prob[d.label == 0].to_numpy(), own)
            for h, d in stored.groupby("set") if h in ("montgomery", "india_dadb")}


def judge(hospital, threshold: float) -> tuple[float, float]:
    tb, others, _ = hospital
    return float(np.mean(tb >= threshold)), float(np.mean(others >= threshold))


def fair(hospitals: dict, aims=AIMS, sizes=(20, 40, 100), draws: int = 300, seed: int = 0) -> pd.DataFrame:
    rng, rows = np.random.default_rng(seed), []
    for name, hospital in hospitals.items():
        tb, others, own = hospital
        for aim in aims:
            rows.append(("start", aim, 0, name, *judge(hospital, own[aim]), np.nan))
            for k in sorted({max(k, tb_films_needed(aim)) for k in sizes}):
                y, found = np.r_[np.ones(k, int), np.zeros(k, int)], {rule: [] for rule in RULES}
                for _ in range(draws):
                    p = np.r_[rng.choice(tb, k), rng.choice(others, k)]
                    for rule, threshold in RULES.items():
                        found[rule].append(judge(hospital, threshold(y, p, own[aim], aim)))
                for rule, f in found.items():
                    rows.append((rule, aim, k, name, *np.mean(f, 0), np.quantile([tb for tb, _ in f], 0.05)))
    return pd.DataFrame(rows, columns=["rule", "aim", "tb_films", "hospital", "tb_found", "others_flagged", "tb_found_unlucky_5%"])


def worst(hospitals: dict, aim: float = 0.95, runs: int = 20, marks=(20, 40, 100, 200, 400), seed: int = 0) -> pd.DataFrame:
    rng, rows = np.random.default_rng(seed), []
    for name, hospital in hospitals.items():
        tb, others, own = hospital
        for rule, threshold in RULES.items():
            for _ in range(runs):
                in_use, seen = own[aim], []
                for n in range(5, marks[-1] + 1, 5):
                    seen += list(rng.choice(tb[tb >= in_use], 5))
                    if n >= tb_films_needed(aim):
                        in_use = threshold(np.r_[np.ones(n, int), np.zeros(20, int)], np.r_[seen, rng.choice(others, 20)], own[aim], aim)
                    if n in marks:
                        rows.append((rule, aim, n, name, *judge(hospital, in_use)))
    columns = ["rule", "aim", "tb_films", "hospital", "tb_found", "others_flagged"]
    return pd.DataFrame(rows, columns=columns).groupby(columns[:4], as_index=False).mean()


def show(title: str, table: pd.DataFrame, by: list[str]) -> None:
    print(f"\n{title}\n{table.groupby(by)[[c for c in table if c.startswith(('tb_found', 'others'))]].mean().round(3).to_string()}", flush=True)


def main():
    hospitals = left_out()
    a, b = fair(hospitals), worst(hospitals)
    show("fair, mean of the five hospitals", a, ["aim", "tb_films", "rule"])
    show("fair, aim 95%, 20 TB films or none", a[(a.aim == 0.95) & (a.tb_films <= 20)], ["hospital", "rule"])
    show("worst, aim 95%, mean of the five hospitals", b, ["rule", "tb_films"])
    c = fair(in_the_app(), aims=(0.95,), draws=3000)
    show("fair, the model in the app at the outside hospitals, aim 95%", c, ["hospital", "tb_films", "rule"])
    pd.concat([a.assign(case="fair"), b.assign(case="worst"), c.assign(case="fair, the model in the app")]).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
