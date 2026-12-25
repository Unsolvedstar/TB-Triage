"""
Experiment: where does v2's "low resolution looks like TB" come from, and can the
probe be retrained without it?

Sharpness check (training films): in the Kaggle sources TB films are much softer
than normals (Kaggle "NLM" TB vs normal, old digitised Belarus TB vs clean RSNA
normals), so blur predicts TB there. Shrinking a film to 256 px softens it, and v2
then flags most non-TB films (shortcut_stress.py).

Here the deployed probe recipe (frozen CXR DenseNet features, floored scaler,
class-balanced logistic regression, C by validation AUC, threshold at 95% validation
sensitivity) is refitted on different training mixes and scored on:
  * the usual evaluation sets (from the cached features), and
  * the shortcut_stress films clean, shrunk to 256 px, and photographed (features
    computed through the full app pipeline).
The "+ 256 px copies" mix adds shrunk copies of 1,000 TB and 1,000 non-TB training
films with their labels, so blur stops being evidence for either class.
"photographed film" is never trained on: it checks the fix generalises.

    python scripts/research/source_mix_probe.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from shortcut_stress import _shrink, films, model_input, photographed_film
from src.eval_cross_source import load_classifier
from src.lung_crop import load_segmentation_model
from src.ood import extract_features
from src.train import find_threshold_for_target_sensitivity

FEATURES = Path("data/cache/features/densenet121_cxr.npz")
AUG_FEATURES = Path("data/cache/features/densenet121_cxr_down256.npz")
STRESS_FEATURES = Path("outputs/research/source_mix_stress_features.npz")
KAGGLE = {"kaggle_shenzhen", "kaggle_rsna", "kaggle_belarus"}
CS = (0.003, 0.01, 0.03, 0.1, 0.3)
EXTERNAL = {"Montgomery": "data/processed/montgomery_eval_manifest.csv",
            "Pakistan": "data/processed/pakistan_eval_manifest.csv"}
VERSIONS = {"clean": lambda im, rng: im,
            "256 px": lambda im, rng: _shrink(im, 256).convert("RGB"),
            "photographed": photographed_film}


def load_store(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return dict(zip(z["paths"].tolist(), z["feats"]))


def save_store(path: Path, store: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(store)
    np.savez(path, paths=np.array(keys), feats=np.stack([store[k] for k in keys]))


def featurise(images, model, seg_model, seg_config, device) -> np.ndarray:
    x = torch.stack([model_input(im, seg_model, seg_config, device) for im in images])
    with torch.no_grad():
        return extract_features(model, "densenet121_cxr", x).numpy()


def augmented_features(train: pd.DataFrame, per_class: int, model, seg, device) -> pd.DataFrame:
    """Features of 256-px copies of per_class TB and per_class non-TB training films (cached)."""
    pick = pd.concat([g.sample(per_class, random_state=0) for _, g in train.groupby("label")])
    store = load_store(AUG_FEATURES) if AUG_FEATURES.exists() else {}
    todo = [p for p in pick.filepath if p not in store]
    for i in range(0, len(todo), 32):
        chunk = todo[i:i + 32]
        ims = [_shrink(Image.open(p).convert("RGB"), 256).convert("RGB") for p in chunk]
        store.update(zip(chunk, featurise(ims, model, *seg, device)))
        if i % 320 == 0:
            print(f"  256-px copies {i + len(chunk)}/{len(todo)}", flush=True)
            save_store(AUG_FEATURES, store)
    save_store(AUG_FEATURES, store)
    return pick.assign(feat=[store[p] for p in pick.filepath])


def stress_features(df: pd.DataFrame, model, seg, device) -> dict:
    if STRESS_FEATURES.exists():
        with np.load(STRESS_FEATURES) as z:
            return {k: z[k] for k in z.files}
    out = {v: [] for v in VERSIONS}
    for i, f in df.iterrows():
        rng = np.random.default_rng(i)
        orig = Image.open(f.filepath).convert("RGB")
        feats = featurise([fn(orig, rng) for fn in VERSIONS.values()], model, *seg, device)
        for v, x in zip(VERSIONS, feats):
            out[v].append(x)
        if i % 40 == 0:
            print(f"  stress films {i + 1}/{len(df)}", flush=True)
    out = {k: np.stack(v) for k, v in out.items()}
    STRESS_FEATURES.parent.mkdir(parents=True, exist_ok=True)
    np.savez(STRESS_FEATURES, **out)
    return out


def fit_probe(Xtr, ytr, Xva, yva):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.maximum(sd, np.median(sd))
    z = lambda X: (X - mu) / sd
    best = max(((roc_auc_score(yva, c.predict_proba(z(Xva))[:, 1]), C, c) for C in CS
                for c in [LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(z(Xtr), ytr)]),
               key=lambda t: t[0])
    val_auc, C, clf = best
    logit = lambda X: clf.decision_function(z(X))
    p_va = 1 / (1 + np.exp(-logit(Xva)))
    t = find_threshold_for_target_sensitivity(yva, p_va, 0.95)
    return logit, float(np.log(t / (1 - t))), val_auc, C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_v2.csv")
    ap.add_argument("--aug-per-class", type=int, default=1000)
    ap.add_argument("--out", default="outputs/research/source_mix_probe.csv")
    args = ap.parse_args()

    store = load_store(FEATURES)
    m = pd.read_csv(args.manifest)
    m["feat"] = [store[p] for p in m.filepath]
    ext = {k: pd.read_csv(v) for k, v in EXTERNAL.items()}
    for d in ext.values():
        d["feat"] = [store[p] for p in d.filepath]

    device = torch.device("cpu")
    seg = load_segmentation_model(device)
    model, _ = load_classifier(Path("models"), "best_model_v2.1.pt", "config_v2.1.json", device)  # for its features only
    stress_df = films(args.manifest, 99)
    stress = stress_features(stress_df, model, seg, device)
    ys = stress_df.label.to_numpy()

    # Sanity check: live-pipeline features of the clean films vs the cached ones.
    cached = np.stack([store[p] for p in stress_df.filepath])
    r = np.corrcoef(cached.ravel(), stress["clean"].ravel())[0, 1]
    print(f"live vs cached features, clean stress films: r = {r:.4f}")

    train, val, test = (m[m.split == s] for s in ("train", "val", "test"))
    aug = augmented_features(train, args.aug_per_class, model, seg, device)
    mixes = {
        "all sources (deployed recipe)": (train, val, None),
        "all sources + 256 px copies": (train, val, aug),
        "without Kaggle sources": (train[~train.source.isin(KAGGLE)], val[~val.source.isin(KAGGLE)], None),
        "TBX11K only": (train[train.source == "tbx11k"], val[val.source == "tbx11k"], None),
    }

    X = lambda d: np.stack(d.feat.to_numpy())
    rows = []
    for name, (tr, va, extra) in mixes.items():
        if extra is not None:
            tr = pd.concat([tr, extra])
        logit, thr, val_auc, C = fit_probe(X(tr), tr.label.to_numpy(), X(va), va.label.to_numpy())
        s_test = logit(X(test))
        tbx = (test.source == "tbx11k").to_numpy()
        row = {"training mix": name, "train films": len(tr), "C": C, "val AUC": val_auc,
               "internal test AUC": roc_auc_score(test.label, s_test),
               "within-TBX11K test AUC": roc_auc_score(test.label[tbx], s_test[tbx])}
        for k, d in ext.items():
            row[f"{k} AUC"] = roc_auc_score(d.label, logit(X(d)))
            row[f"{k} non-TB flagged"] = (logit(X(d))[d.label.to_numpy() == 0] >= thr).mean()
        clean = logit(stress["clean"])
        gap = clean[ys == 1].mean() - clean[ys == 0].mean()
        for v in VERSIONS:
            s = logit(stress[v])
            row[f"stress AUC {v}"] = roc_auc_score(ys, s)
            row[f"stress non-TB flagged {v}"] = (s[ys == 0] >= thr).mean()
            row[f"stress TB flagged {v}"] = (s[ys == 1] >= thr).mean()
            if v != "clean":
                row[f"stress non-TB shift {v}"] = ((s - clean)[ys == 0] / gap).mean()
        rows.append(row)
        print(f"{name}: val {val_auc:.3f}, test {row['internal test AUC']:.3f}, "
              f"non-TB flagged clean/256/photo {row['stress non-TB flagged clean']:.2f}/"
              f"{row['stress non-TB flagged 256 px']:.2f}/{row['stress non-TB flagged photographed']:.2f}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(out.set_index("training mix").T.round(3).to_string())


if __name__ == "__main__":
    main()
