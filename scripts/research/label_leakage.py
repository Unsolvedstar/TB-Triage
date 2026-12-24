"""
Experiment: how much of each dataset's TB label can be predicted without looking
at the lungs?

Every film is squashed to 256x256 and described only by pixels outside the
lungs: its four corners (shoulder, air, arm, abdomen, film edge, labels), its
outer 12% frame, and/or its original size and aspect ratio. A gradient-boosted
classifier is cross-validated on those features within each dataset. AUC near
0.5 means the label is not visible from acquisition and framing; AUC near 1.0
means a model can score well on that dataset without detecting TB at all.

    python scripts/research/label_leakage.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.eval_cross_source import bootstrap_ci

SIZE = 256


def region_mask(region: str) -> np.ndarray:
    """Pixels of a 256x256 film the classifier may look at. 'frame' is the outer 12%
    on every side (can still clip a lung apex or edge); 'corners' is four 15% squares
    (shoulder, air, arm, abdomen: no lung on a normally framed PA film)."""
    m = np.zeros((SIZE, SIZE), bool)
    if region == "frame":
        f = int(SIZE * 0.12)
        m[:] = True
        m[f:-f, f:-f] = False
    elif region == "corners":
        c = int(SIZE * 0.15)
        for ys in (slice(0, c), slice(-c, None)):
            for xs in (slice(0, c), slice(-c, None)):
                m[ys, xs] = True
    else:
        raise ValueError(region)
    return m


REGIONS = {"frame": region_mask("frame"), "corners": region_mask("corners")}


def film_features(path: str) -> dict:
    """{'size': [w, h, w/h], 'frame': [...], 'corners': [...]} for one film."""
    im = Image.open(path)
    w, h = im.size
    a = np.asarray(im.convert("L").resize((SIZE, SIZE), Image.BILINEAR), np.float32)
    grad = np.zeros_like(a)
    grad[1:-1, 1:-1] = np.abs(a[2:, 1:-1] + a[:-2, 1:-1] + a[1:-1, 2:] + a[1:-1, :-2] - 4 * a[1:-1, 1:-1])
    out = {"size": np.array([w, h, w / h], np.float32)}
    for name, mask in REGIONS.items():
        v, g = a[mask], grad[mask]
        out[name] = np.r_[np.histogram(v, bins=16, range=(0, 256))[0] / v.size,
                          np.percentile(v, [1, 10, 50, 90, 99]), v.mean(), v.std(),
                          (v < 10).mean(), (v > 245).mean(), g.mean(), np.percentile(g, 90)]
    return out


FEATURE_SETS = {
    "size only": ["size"],
    "corners (no lung)": ["corners"],
    "frame (outer 12%)": ["frame"],
    "frame + size": ["frame", "size"],
}


def datasets(manifest: str) -> dict:
    m = pd.read_csv(manifest)
    ev = m[m.split.isin(["val", "test"])]
    sets = {
        "Pakistan (external)": pd.read_csv("data/processed/pakistan_eval_manifest.csv"),
        "Montgomery (external)": pd.read_csv("data/processed/montgomery_eval_manifest.csv"),
        "DA/DB New Delhi (external, two machines)": pd.read_csv("data/processed/dadb_eval_manifest.csv"),
        "TBX11K (val+test)": ev[ev.source == "tbx11k"],
        'Kaggle "NLM" (val+test)': ev[ev.source == "kaggle_shenzhen"],
        "Kaggle RSNA normal vs Belarus TB (v1's main sources)":
            pd.concat([g.sample(min(len(g), 600), random_state=0)
                       for _, g in m[m.source.isin(["kaggle_rsna", "kaggle_belarus"])].groupby("label")]),
    }
    return {k: v[["filepath", "label"]].reset_index(drop=True) for k, v in sets.items()}


def out_of_fold(X, y) -> np.ndarray:
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, class_weight="balanced")
    return cross_val_predict(clf, X, y, cv=folds, method="predict_proba")[:, 1]


def stratified_auc(y, score, strata) -> tuple[float, float]:
    """AUC counting only TB/non-TB pairs in the same stratum (pairs-weighted mean of the
    per-stratum AUCs), and the share of all TB/non-TB pairs that were compared."""
    num = den = 0.0
    for k in np.unique(strata):
        m = strata == k
        pos, neg = y[m].sum(), (1 - y[m]).sum()
        if pos and neg:
            num += roc_auc_score(y[m], score[m]) * pos * neg
            den += pos * neg
    return (num / den if den else np.nan), den / (y.sum() * (1 - y).sum())


MODEL_PROBS = {"v1": "outputs/eval/v1_probs.csv", "v2": "outputs/eval/cxr_probe_probs.csv",
               "v2.1": "outputs/eval/cxr_probe_lowres_probs.csv"}


def shortcut_adjusted(films: pd.DataFrame, n_strata=5, n_boot=500, seed=0) -> pd.DataFrame:
    """Each model's AUC overall and within strata of the corners-only score: if a model
    only used what the corners reveal, its AUC inside a stratum would fall towards 0.5."""
    rows = []
    rng = np.random.default_rng(seed)
    for model, path in MODEL_PROBS.items():
        probs = pd.read_csv(path)[["filepath", "prob"]].drop_duplicates("filepath")
        for name, d in films.merge(probs, on="filepath").groupby("dataset", sort=False):
            y, p = d.label.to_numpy(), d.prob.to_numpy()
            strata = pd.qcut(d.corner_score.rank(method="first"), n_strata, labels=False).to_numpy()
            auc_s, coverage = stratified_auc(y, p, strata)
            boots = []
            for _ in range(n_boot):
                i = rng.integers(0, len(y), len(y))
                if 0 < y[i].sum() < len(i):
                    boots.append(stratified_auc(y[i], p[i], strata[i])[0])
            # Model scores exist for the internal test split only, not val.
            rows.append({"model": model, "dataset": name.replace("val+test", "test"), "films": len(y), "tb": int(y.sum()),
                         "auc": roc_auc_score(y, p), "corners_auc": roc_auc_score(y, d.corner_score),
                         "auc_within_corner_strata": auc_s,
                         "ci_low": np.nanpercentile(boots, 2.5), "ci_high": np.nanpercentile(boots, 97.5),
                         "pairs_compared": coverage})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_v2.csv")
    ap.add_argument("--out-dir", default="outputs/research")
    ap.add_argument("--adjust-only", action="store_true",
                    help="reuse label_leakage_films.csv and only redo the model comparison")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if not args.adjust_only:
        rows, per_film = [], []
        for name, df in datasets(args.manifest).items():
            feats = [film_features(p) for p in df.filepath]
            y = df.label.to_numpy()
            for fs, parts in FEATURE_SETS.items():
                X = np.stack([np.concatenate([f[k] for k in parts]) for f in feats])
                oof = out_of_fold(X, y)
                auc = roc_auc_score(y, oof)
                lo, hi = bootstrap_ci(y, oof, roc_auc_score, n_boot=1000)
                rows.append({"dataset": name, "features": fs, "films": len(y), "tb": int(y.sum()),
                             "auc": auc, "ci_low": lo, "ci_high": hi})
                print(f"{name:55s} {fs:18s} n={len(y):5d}  AUC {auc:.3f} ({lo:.3f}-{hi:.3f})", flush=True)
                if fs == "corners (no lung)":
                    per_film.append(df.assign(dataset=name, corner_score=oof))
        pd.DataFrame(rows).to_csv(out / "label_leakage.csv", index=False)
        pd.concat(per_film).to_csv(out / "label_leakage_films.csv", index=False)

    adjusted = shortcut_adjusted(pd.read_csv(out / "label_leakage_films.csv"))
    adjusted.to_csv(out / "label_leakage_model_auc.csv", index=False)
    with pd.option_context("display.width", 220):
        print(adjusted.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
