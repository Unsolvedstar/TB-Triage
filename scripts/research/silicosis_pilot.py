"""
Trial: can the open silicosis films train a silicosis detector, and do more films help?

Fits a small silicosis-vs-rest classifier on frozen chest X-ray features, using the films of
data/processed/silicosis_films.csv plus TB and non-TB films from the TB training set. It is
an experiment: nothing is saved for the app to use.

Almost every silicosis film comes from a teaching set and almost every other film from
somewhere else, so a model can score well by recognising the teaching set instead of the
disease. Every result is therefore for a silicosis source the model never saw:
  * same source: silicosis against that source's own films without dust disease
  * false alarms: TB and non-TB films called silicosis, at the cut-off that catches 90% of
    that source's silicosis. These films come from hospitals the trial was not trained on
    either (Montgomery and New Delhi; the Pakistan films are too small for resnet512)

Encoders: densenet224 is the one of the app's v2 models (224-px input); resnet512 reads films at 512 px, where
small silicosis spots survive better. It downloads its weights on first use.

    python scripts/download_silicosis_data.py
    python scripts/research/silicosis_pilot.py [--encoder resnet512]
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from silicosis_check import FILMS, first_copies
from src.dataset import build_transforms, preprocess_with_box
from src.image_io import load_film
from src.lung_crop import load_segmentation_model
from src.model import build_model
from src.ood import extract_features
from src.train import EXTERNAL_SETS

FEATURES = Path("data/cache/features")
SIDE = {"densenet224": 224, "resnet512": 512}
SILICOSIS = ["silicosis", "silicosis_pattern"]
NO_DUST_DISEASE = ["clear", "other_findings"]
HOSPITALS = ["montgomery", "india_dadb"]
SAME_SOURCE_REST = [*NO_DUST_DISEASE, "other_dust_disease"]
SIZES = [5, 10, 20, 30, 40, 60, 80, 120]
CATCH = 0.90
C = 0.01


def start_worker(encoder: str) -> None:
    global app
    torch.set_num_threads(2)
    device = torch.device("cpu")
    if encoder == "densenet224":
        model = build_model("densenet121_cxr").eval()
        transform = build_transforms(train=False, cached=True)
        encode = lambda img: extract_features(model, "densenet121_cxr", transform(img.convert("RGB"))[None])[0]
    else:
        import torchxrayvision as xrv
        model = xrv.models.ResNet(weights="resnet50-res512-all").eval()
        encode = lambda img: model.features(
            torch.from_numpy(np.asarray(img.convert("L"), np.float32) / 255 * 2048 - 1024)[None, None])[0]
    app = (encode, SIDE[encoder], device, *load_segmentation_model(device))


def describe(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Features of a film after the app's lung crop and contrast step, and a thumbnail for finding repeats."""
    encode, side, device, seg_model, seg_config = app
    film = load_film(Path(path).read_bytes(), Path(path).name).image.convert("RGB")
    prepared = preprocess_with_box(film, seg_model, seg_config, device)[0].resize((side, side), Image.BILINEAR)
    with torch.no_grad():
        features = encode(prepared).numpy().astype(np.float32)
    thumb = np.asarray(prepared.convert("L").resize((64, 64), Image.BILINEAR), np.float32).ravel()
    thumb -= thumb.mean()
    return features, thumb / (np.linalg.norm(thumb) + 1e-6)


def film_features(paths: list[str], encoder: str, workers: int) -> tuple[np.ndarray, np.ndarray]:
    """describe() for every film; results are stored, and reused while the film's file is unchanged."""
    store_path = FEATURES / f"silicosis_pilot_{encoder}.npz"
    keys = [f"{p}|{Path(p).stat().st_size}" for p in paths]
    store = {}
    if store_path.exists():
        with np.load(store_path, allow_pickle=False) as z:
            store = {k: v for k, *v in zip(z["films"].tolist(), z["features"], z["thumbs"])}
    missing = [i for i, k in enumerate(keys) if k not in store]
    if missing:
        with ProcessPoolExecutor(workers, initializer=start_worker, initargs=(encoder,)) as pool:
            store.update(zip([keys[i] for i in missing], pool.map(describe, [paths[i] for i in missing], chunksize=4)))
        np.savez(store_path, films=np.array(list(store)), features=np.stack([v[0] for v in store.values()]),
                 thumbs=np.stack([v[1] for v in store.values()]))
    return np.stack([store[k][0] for k in keys]), np.stack([store[k][1] for k in keys])


def fit(silicosis: np.ndarray, same_source: np.ndarray, tb_set: np.ndarray):
    """Silicosis-vs-rest score. The silicosis sources' films without silicosis carry half of the
    "rest" weight, however few they are, so that telling the sources apart helps much less. It
    still helps a little: no film of the TB set has silicosis."""
    X = np.concatenate([silicosis, same_source, tb_set])
    y = np.r_[np.ones(len(silicosis)), np.zeros(len(same_source) + len(tb_set))]
    w = np.r_[np.full(len(silicosis), 1 / len(silicosis)), np.full(len(same_source), 0.5 / len(same_source)),
              np.full(len(tb_set), 0.5 / len(tb_set))] * len(X) / 2
    mean, sd = X.mean(0), X.std(0)
    sd = np.maximum(sd, np.median(sd[sd > 0]))  # floor as in scripts/linear_probe.py; resnet512 has many all-zero features
    clf = LogisticRegression(C=C, max_iter=2000).fit((X - mean) / sd, y, sample_weight=w)
    return lambda F: clf.decision_function((F - mean) / sd)


def score_unseen(X, group, source, held_out, tb_train, tb_test, n=None, seed=0) -> dict:
    """Train without the source `held_out` (on n silicosis films, or all there are) and score its films."""
    here = source == held_out
    pos = np.flatnonzero(~here & np.isin(group, SILICOSIS))
    if n is not None:
        pos = np.random.default_rng(seed).choice(pos, n, replace=False)
    score = fit(X[pos], X[~here & np.isin(group, SAME_SOURCE_REST)], tb_train)
    return {"source": held_out, "n": len(pos), "seed": seed, "films": score(X[here]),
            **{name: score(F) for name, F in tb_test.items()}}


def auc(pos, neg) -> float:
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])


def false_alarms(silicosis, other) -> float:
    """Share of `other` called silicosis at the cut-off that catches CATCH of the silicosis films."""
    return float(np.mean(other >= np.quantile(silicosis, 1 - CATCH)))


def summarise(results: list[dict], group, source, resample=None) -> dict:
    """Pools the unseen sources: AUC over all same-source pairs, false alarms weighted by silicosis films."""
    pick = (lambda a: resample.choice(a, len(a))) if resample else (lambda a: a)
    wins = pairs = films = 0
    alarms = {}
    for r in results:
        g = group[source == r["source"]]
        p, q = pick(r["films"][np.isin(g, SILICOSIS)]), pick(r["films"][np.isin(g, NO_DUST_DISEASE)])
        if len(q):
            wins, pairs = wins + auc(p, q) * len(p) * len(q), pairs + len(p) * len(q)
        for name in ("tb", "non_tb"):
            alarms[name] = alarms.get(name, 0) + false_alarms(p, pick(r[name])) * len(p)
        films += len(p)
    return {"same_source_auc": wins / pairs, "tb_called_silicosis": alarms["tb"] / films,
            "non_tb_called_silicosis": alarms["non_tb"] / films}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=SIDE, default="densenet224")
    ap.add_argument("--films", default="data/processed/silicosis_films.csv")
    ap.add_argument("--manifest", default="data/processed/manifest_v2.csv")
    ap.add_argument("--out", default="outputs/research/silicosis_pilot.csv")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--tb-films", type=int, default=500, help="TB and non-TB training films to use, each")
    args = ap.parse_args()

    films = pd.read_csv(args.films, keep_default_na=False)
    films = films[[(FILMS / f).exists() for f in films.file]].reset_index(drop=True)
    X, thumbs = film_features([str(FILMS / f) for f in films.file], args.encoder, args.workers)
    once = first_copies(thumbs) == np.arange(len(films))
    films, X = films[once].reset_index(drop=True), X[once]
    group, source = films.group.to_numpy(), films.source.to_numpy()
    print("Different pictures on disk:")
    print(films.pivot_table(index="group", columns="source", values="file", aggfunc="count", fill_value=0).to_string())

    # The same random TB-set films for both encoders
    manifest = pd.read_csv(args.manifest)
    pick = lambda label: manifest[(manifest.split == "train") & (manifest.label == label)].filepath.sample(
        frac=1, random_state=0)[:args.tb_films].tolist()
    tb_train = film_features(pick(0) + pick(1), args.encoder, args.workers)[0]
    other = pd.concat([pd.read_csv(EXTERNAL_SETS[h]).assign(hospital=h) for h in HOSPITALS])
    F = film_features(other.filepath.tolist(), args.encoder, args.workers)[0]
    hospital = {name: other.hospital[other.label == label].to_numpy() for name, label in (("tb", 1), ("non_tb", 0))}
    tb_test = {"tb": F[(other.label == 1).to_numpy()], "non_tb": F[(other.label == 0).to_numpy()]}

    count = lambda s, groups: int(np.isin(group[source == s], groups).sum())
    held_out = [s for s in np.unique(source) if count(s, SILICOSIS) >= 5]
    pool = {s: int(np.isin(group, SILICOSIS).sum()) - count(s, SILICOSIS) for s in held_out}
    run = lambda jobs: Parallel(args.workers)(
        delayed(score_unseen)(X, group, source, s, tb_train, tb_test, n, seed) for s, n, seed in jobs)

    full = run([(s, None, 0) for s in held_out])
    rows = []
    for r in full:
        g, s = group[source == r["source"]], r["films"]
        p, q, d = (s[np.isin(g, k)] for k in (SILICOSIS, NO_DUST_DISEASE, ["other_dust_disease"]))
        rows.append({"unseen_source": r["source"], "trained_on": r["n"], "silicosis": len(p), "no_dust_disease": len(q),
                     "auc": auc(p, q) if len(q) else np.nan, "other_dust": len(d), "auc_other_dust": auc(p, d) if len(d) else np.nan,
                     "tb_called_silicosis": false_alarms(p, r["tb"]), "non_tb_called_silicosis": false_alarms(p, r["non_tb"])})
        films.loc[source == r["source"], "score"] = s
    print(f"\n{args.encoder}: each source scored by a model that never saw it (cut-off catches {CATCH:.0%} of its silicosis)")
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    by_hospital = [{"hospital": h, "tb_films": int((hospital["tb"] == h).sum()), "non_tb_films": int((hospital["non_tb"] == h).sum()),
                    **summarise([{**r, **{k: r[k][hospital[k] == h] for k in hospital}} for r in full], group, source)}
                   for h in HOSPITALS]
    print("\nFalse alarms by hospital (average over the models above):")
    print(pd.DataFrame(by_hospital).drop(columns="same_source_auc").round(2).to_string(index=False))
    rng = np.random.default_rng(0)
    boots = pd.DataFrame([summarise(full, group, source, rng) for _ in range(500)])
    print("\nAll sources together (95% range):")
    for k, v in summarise(full, group, source).items():
        print(f"  {k:24s} {v:.2f} ({boots[k].quantile(.025):.2f} to {boots[k].quantile(.975):.2f})")

    # More films: only sizes that every source can be tested with, so that the rows compare like with like
    sizes = [n for n in SIZES if n <= min(pool.values())]
    results = run([(s, n, seed) for n in sizes for seed in range(args.repeats) for s in held_out])
    k = len(held_out)
    curve = pd.DataFrame([{"silicosis_films": results[i]["n"], **summarise(results[i:i + k], group, source)}
                          for i in range(0, len(results), k)])
    table = curve.groupby("silicosis_films").mean()
    table.loc["all"] = summarise(full, group, source)
    print(f"\nSilicosis films in training (average of {args.repeats} random picks):")
    print(table.round(2).to_string())

    out = Path(args.out)
    out = out.with_name(f"{out.stem}_{args.encoder}{out.suffix}")
    out.parent.mkdir(parents=True, exist_ok=True)
    films[["source", "file", "group", "finding", "score"]].to_csv(out, index=False)
    curve.to_csv(out.with_name(f"{out.stem}_curve.csv"), index=False)


if __name__ == "__main__":
    main()
