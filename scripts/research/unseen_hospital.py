"""
How well does a recipe find TB at a hospital it has never seen?

Every hospital set that holds both classes is left out in turn: the recipe is trained on all the
others and scored on the one left out. That uses about 1,700 TB films as "unseen" ones, against 58
at Montgomery alone, so recipes that differ by a few points can be told apart. The sets share almost
no films (thumbnail matching: ten pairs of healthy films, no TB films).

Four recipes are compared on the same films:
  * v2.1's: DenseNet-121 features, one score per film (scripts/linear_probe.py)
  * RAD-DINO's features, one score per film, every hospital and class counting the same
  * RAD-DINO's features, a score for every part of the lung (scripts/rad_dino_probe.py)
  * v3's: the same, and 2,995 of RSNA's films with pneumonia or another abnormality in training

Rule for choosing a new model, written down on 24 Dec 2026 before any new recipe was scored:
  1. The measure is the mean AUC over the five left-out hospitals. A recipe beats v2.1's if it is
     at least 0.01 higher and the 95% interval of the difference (`compare`) lies above 0.
  2. It may not lose more than 0.01 AUC on the validation films of the training hospitals.
  3. The best mean wins. Within 0.005 of the best, the simplest recipe wins (fewest networks, then
     fewest settings).
  4. Only the winner is scored on the internal test films and on the altered films, once.
  5. The cut-off is judged as well: set on the training hospitals only, what share of TB does it
     find at the hospital left out?
Settings tried here are chosen on the same five hospitals that measure them, so small gains are
partly luck. That is why the rule asks for 0.01 and an interval.

RSNA's sick films were not part of the plan. The best recipe without them failed point 2, though only
just: 0.0101 below v2.1 on the validation films. With them it is 0.0065 below, and at the hospitals
left out it does as well as before.

TBX11K and the Kaggle set are left out whole, and that includes their internal test films. No model
that scored them had trained on them, but they had a part in choosing the recipe. --without-test-films
repeats the comparison without them.

Pakistan is reported but never counted: its TB films and its normal films come from different image
sources, so a good score there does not show that a model finds TB (README, experiment 2).

    python scripts/linear_probe.py --lowres-copies 1000    # DenseNet-121 features
    python scripts/rad_dino_probe.py features              # RAD-DINO features
    python scripts/research/unseen_hospital.py             # then a few minutes
"""
import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from rad_dino_probe import (SAME_HOSPITAL, Store, cut_off, film_scores, film_weights, fit_parts, groups, main_directions,
                            moments, project, unseen_scores)

warnings.filterwarnings("ignore", message=".*was deprecated in version 1.10.*", category=FutureWarning)

FEATURE_DIR = Path("data/cache/features")
MANIFEST = "data/processed/manifest_v3.csv"
EXTERNAL = {"montgomery": "data/processed/montgomery_eval_manifest.csv",
            "dadb": "data/processed/dadb_eval_manifest.csv",
            "pakistan": "data/processed/pakistan_eval_manifest.csv"}
# Hospitals with TB and non-TB films of their own, so a score within them means something.
SITES = ("tbx11k", "shenzhen", "kaggle_shenzhen", "montgomery", "dadb")


def films() -> pd.DataFrame:
    """Every film of the TB set and the outside sets: filepath, label, source, site (its hospital), split, subgroup."""
    df = pd.read_csv(MANIFEST)[["filepath", "label", "source", "split", "subgroup"]]
    ext = [pd.read_csv(p)[["filepath", "label"]].assign(source=name, split="external") for name, p in EXTERNAL.items()]
    df = pd.concat([df, *ext], ignore_index=True)
    return df.assign(site=df.source.replace(SAME_HOSPITAL))


def load_store(name: str) -> dict:
    with np.load(FEATURE_DIR / f"{name}.npz", allow_pickle=False) as z:
        return dict(zip(z["paths"].tolist(), z["feats"]))


class Probe:
    """Standardise with a sigma floor (at the median sigma), then class-balanced logistic regression."""

    def __init__(self, C: float = 0.1, floor: float = 1.0):
        self.C, self.floor = C, floor

    def fit(self, X, y, weight=None):
        self.mu = X.mean(0)
        sd = X.std(0)
        self.sd = np.maximum(sd, self.floor * np.median(sd))
        self.clf = LogisticRegression(C=self.C, class_weight="balanced", max_iter=3000)
        self.clf.fit((X - self.mu) / self.sd, y, sample_weight=weight)
        return self

    def logit(self, X):
        return self.clf.decision_function((X - self.mu) / self.sd)


def spec_at(y, s, sensitivity: float) -> float:
    """Specificity at the cut-off that finds this share of the TB films."""
    cut = np.quantile(s[y == 1], 1 - sensitivity, method="lower")
    return float(np.mean(s[y == 0] < cut))


def leave_one_out(df: pd.DataFrame, fit_predict, sites=SITES) -> dict:
    """fit_predict(train rows, test rows) -> scores for the test rows. Returns {site: (labels, scores)}."""
    out = {}
    for site in sites:
        train = df[(df.site != site) & (df.site != "pakistan")]
        test = df[df.site == site]
        out[site] = (test.label.to_numpy(), np.asarray(fit_predict(train, test), dtype=np.float64))
    return out


def mean_auc(res: dict) -> float:
    return float(np.mean([roc_auc_score(y, s) for y, s in res.values()]))


def summary(res: dict) -> str:
    aucs = [roc_auc_score(y, s) for y, s in res.values()]
    specs = [spec_at(y, s, 0.90) for y, s in res.values()]
    return "  ".join(f"{n[:10]} {a:.3f}/{p:.0%}" for n, a, p in zip(res, aucs, specs)) + \
        f"  | mean {np.mean(aucs):.3f} / {np.mean(specs):.0%}"


def _auc(pos, neg) -> float:
    """AUC by the rank formula (fast; ignores ties)."""
    r = np.argsort(np.argsort(np.concatenate([pos, neg])))[:len(pos)].sum()
    return (r - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg))


def compare(new: dict, old: dict, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Difference in mean AUC (new - old) with its 95% interval: films are redrawn within each
    hospital and class, the same ones for both recipes."""
    rng = np.random.default_rng(seed)
    diffs = np.zeros(n_boot)
    for site, (y, s_new) in new.items():
        s_old = old[site][1]
        tb, no = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        for b in range(n_boot):
            i, j = rng.choice(tb, len(tb)), rng.choice(no, min(len(no), 2000))
            diffs[b] += _auc(s_new[i], s_new[j]) - _auc(s_old[i], s_old[j])
    lo, hi = np.percentile(diffs / len(new), [2.5, 97.5])
    return mean_auc(new) - mean_auc(old), float(lo), float(hi)


def with_copies(train: pd.DataFrame, store: dict, copies: dict):
    """Features, labels and sites of the training films, with their altered copies appended."""
    X, y, site = np.stack([store[p] for p in train.filepath]), train.label.to_numpy(), train.site.to_numpy()
    keep = train[train.filepath.isin(copies)]
    if len(keep):
        X = np.concatenate([X, np.stack([copies[p] for p in keep.filepath])])
        y, site = np.concatenate([y, keep.label.to_numpy()]), np.concatenate([site, keep.site.to_numpy()])
    return X, y, site


def v21_recipe(store: dict, copies: dict, C: float = 0.1):
    """v2.1's recipe on any feature store, with its 256-px copies of the training films."""
    def run(train, test):
        X, y, _ = with_copies(train, store, copies)
        return Probe(C).fit(X, y).logit(np.stack([store[p] for p in test.filepath]))
    return run


def film_recipe(store: dict, C: float = 1e-4):
    """One score per film, with every hospital's TB films counting the same, and so its other films."""
    def run(train, test):
        y = train.label.to_numpy()
        X = np.stack([store[p] for p in train.filepath]).astype(np.float64)
        return Probe(C).fit(X, y, film_weights(groups(train.site, y))).logit(np.stack([store[p] for p in test.filepath]))
    return run


def part_recipe(df: pd.DataFrame, sensitivity, cut_offs: dict):
    """v3's recipe. Also puts into cut_offs, for each hospital left out, the cut-off that the other
    hospitals would have set for it: each of them left out in turn as well. For several sensitivities
    it puts in {sensitivity: cut-off}."""
    store = Store(only=set(df.filepath))
    known = df.set_index("filepath").loc[store.paths]
    hospital, y = known.site.to_numpy(str), known.label.to_numpy()
    group = groups(hospital, y)
    all_moments = moments(store, group)
    row = pd.Series(np.arange(len(store.paths)), store.paths)

    def run(train, test):
        X = project(store, main_directions({g: m for g, m in all_moments.items() if g.rsplit("/", 1)[0] in set(train.site)}))
        a, b = row[train.filepath].to_numpy(), row[test.filepath].to_numpy()
        seen_by_none, scores = unseen_scores(X[a], hospital[a], y[a])
        cut = lambda aim: cut_off(hospital[a][seen_by_none], y[a][seen_by_none], scores, aim)
        cut_offs[test.site.iloc[0]] = cut(sensitivity) if np.isscalar(sensitivity) else {aim: cut(aim) for aim in sensitivity}
        return film_scores(X[b], fit_parts(X[a], y[a], film_weights(group[a])))
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensitivity", type=float, default=0.95, help="share of TB that the cut-off should find")
    ap.add_argument("--without-test-films", action="store_true", help="leave the internal test films out altogether")
    ap.add_argument("--out", default="outputs/research/unseen_hospital.csv")
    args = ap.parse_args()
    df = films().drop_duplicates("filepath")
    df = df[(df.site != "pakistan") & ~(args.without_test_films & (df.split == "test"))]
    old = df[df.source != "rsna"]  # v2.1's films
    store, cut_offs = Store(only=set(old.filepath)), {"parts": {}, "v3": {}}
    recipes = {
        "v2.1: DenseNet-121, one score per film": (old, v21_recipe(load_store("densenet121_cxr"), load_store("densenet121_cxr_down256")), None),
        "RAD-DINO, one score per film": (old, film_recipe(dict(zip(store.paths, store.film_features()))), None),
        "RAD-DINO, part by part": (old, part_recipe(old, args.sensitivity, cut_offs["parts"]), "parts"),
        "v3: also learns from RSNA's sick films": (df, part_recipe(df, args.sensitivity, cut_offs["v3"]), "v3")}
    print(f"{len(df)} films. AUC / specificity where 90% of the TB films are found, at the hospital left out:")
    results, rows = {}, []
    for name, (d, recipe, cuts) in recipes.items():
        res = results[name] = leave_one_out(d, recipe)
        print(f"{name:40s}", summary(res), flush=True)
        for site, (y, s) in res.items():
            kind = d.subgroup[d.site == site].to_numpy()
            # TBX11K says what its films without TB show, so TB can also be compared with other lung disease alone
            for part, keep in {site: y >= 0, **({f"{site}, {k}": (y == 1) | (kind == k) for k in ("healthy", "sick_but_no_tb")}
                                                if site == "tbx11k" else {})}.items():
                a, b = y[keep], s[keep]
                row = {"recipe": name, "hospital": part, "films": len(a), "tb": int(a.sum()), "auc": roc_auc_score(a, b),
                       "specificity_at_90": spec_at(a, b, 0.90)}
                if cuts:
                    c = cut_offs[cuts][site]
                    row |= {"sensitivity_at_cut_off": np.mean(b[a == 1] >= c), "specificity_at_cut_off": np.mean(b[a == 0] < c)}
                rows.append(row)
    first, *others = results
    for name in others:
        print("mean AUC, {} against {}: {:+.3f} ({:+.3f} to {:+.3f})".format(name, first, *compare(results[name], results[first])))
    table = pd.DataFrame(rows)
    v3 = table[table.recipe.str.startswith("v3")].drop(columns="recipe")
    print(f"\nv3 with the cut-off that the other hospitals set (aim: {args.sensitivity:.0%} of TB found):")
    print(v3.round(3).to_string(index=False))
    print("mean over the hospitals:", v3[v3.hospital.isin(SITES)].iloc[:, 3:].mean().round(3).to_dict())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
