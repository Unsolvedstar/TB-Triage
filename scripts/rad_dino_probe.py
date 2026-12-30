"""
Fits the TB classifier of model v3 on RAD-DINO's features (src/rad_dino.py).

RAD-DINO itself is not trained. One linear layer on top of it scores each part of the lung, and the
film's score is the log-mean-exp of its parts. The layer learns from film labels alone:

  * A part is 2 x 2 patches of the 280-px lung crop, so a film has 10 x 10. Its 768 features are put
    on one scale and reduced to their 96 main directions, so that a few thousand films are enough.
  * Every hospital's TB films count the same in total, and so do every hospital's other films.
    Otherwise the largest set decides, and the model learns that hospital's look.
  * It trains on v2.1's films and on RSNA's films with pneumonia or another abnormality, as "not TB"
    (scripts/build_training_manifest.py).
  * The cut-off and the scale of the probabilities come from hospitals that the scoring model had
    not seen: each training hospital with both classes is left out in turn. v2.1 took its cut-off
    from the training hospitals' own films, and it found far too little TB elsewhere.

How well the recipe does at hospitals it has not seen: scripts/research/unseen_hospital.py.

    python scripts/rad_dino_probe.py features    # about 4 hours on 8 cores; can be stopped and resumed
    python scripts/rad_dino_probe.py fit --out models/candidates/rad_dino
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from scripts.linear_probe import CachedImages
from src.dataset import film_format
from src.model import build_model
from src.preprocess_cache import build_cache, cache_dir_for
from src.rad_dino import film_features, part_features
from src.recalibrate import AIMS

ARCH = "rad_dino"
FEATURES = Path("data/cache/features/raddino_280")
FILM_SETS = ["data/processed/manifest_v3.csv", "data/processed/montgomery_eval_manifest.csv", "data/processed/dadb_eval_manifest.csv"]
SAME_HOSPITAL = {"kaggle_rsna": "rsna"}  # the Kaggle set's RSNA films and RSNA's own come from one hospital, so they count as one
BLOCK = 64  # films per file
DIRECTIONS = 96
L2 = 0.01
STEPS = 60
SAMPLE = 120  # films per hospital and class that decide the main directions


# ---- features on disk --------------------------------------------------------------------------

class Store:
    """RAD-DINO's features of many films. 10,000 films take 1.6 GB, so they are read block by block.
    only: the paths of the films wanted; by default all that are stored."""

    def __init__(self, folder=None, only=None):
        self.files, paths = [], []
        for f in sorted(Path(folder or FEATURES).glob("*.npz")):
            if not f.name.endswith(".tmp.npz"):
                here = self._read(f, "paths")
                rows = np.flatnonzero([only is None or p in only for p in here])
                self.files.append((f, rows))
                paths.append(here[rows])
        self.paths = np.concatenate(paths) if paths else np.array([], str)

    @staticmethod
    def _read(file, name: str) -> np.ndarray:
        with np.load(file) as z:
            return z[name]

    def blocks(self):
        """(row of the first film, films x parts x 768) for each file."""
        at = 0
        for f, rows in self.files:
            if len(rows):
                yield at, torch.from_numpy(self._read(f, "parts")[rows]).float()
                at += len(rows)

    def film_features(self) -> np.ndarray:
        return np.concatenate([self._read(f, "film")[rows] for f, rows in self.files])


@torch.inference_mode()
def make_features(paths, folder=None, batch: int = 8, workers: int = 6) -> None:
    """Crops the films to the lungs and stores their features, leaving out what is there already."""
    folder = Path(folder or FEATURES)
    folder.mkdir(parents=True, exist_ok=True)
    done, cache_dir = set(Store(folder).paths), cache_dir_for(ARCH)
    todo = [p for p in dict.fromkeys(paths) if p not in done]
    print(f"{len(paths)} films, {len(todo)} to do", flush=True)
    if errors := build_cache(todo, cache_dir, workers, fmt=film_format(ARCH))["errors"]:
        sys.exit("These films could not be prepared:\n" + "\n".join(errors))
    model, start = build_model(ARCH).eval(), time.time()
    for i in range(0, len(todo), BLOCK):
        chunk = todo[i:i + BLOCK]
        film, parts = [], []
        for x in DataLoader(CachedImages(chunk, cache_dir, film_format(ARCH)), batch_size=batch):
            tokens = model.tokens(x)
            film.append(film_features(tokens).numpy())
            parts.append(part_features(tokens[:, 1:]).numpy().astype(np.float16))
        tmp = folder / f"{time.time_ns()}.tmp.npz"
        np.savez(tmp, paths=np.array(chunk), film=np.concatenate(film), parts=np.concatenate(parts))
        tmp.replace(tmp.with_suffix("").with_suffix(".npz"))
        n = i + len(chunk)
        print(f"{n}/{len(todo)} films, {(len(todo) - n) * (time.time() - start) / n / 60:.0f} min left", flush=True)


def stored_films(paths) -> Store:
    """The features of these films, made first where they are missing."""
    make_features(paths)
    return Store(only=set(paths))


@torch.inference_mode()
def tb_log_odds(store: Store, model) -> np.ndarray:
    """What a fitted model says about every film of the store."""
    return torch.cat([model.classifier.log_odds(model.classifier.part(parts)[..., 0]) for _, parts in store.blocks()]).numpy()


# ---- the recipe --------------------------------------------------------------------------------

def moments(store: Store, group: np.ndarray, seed: int = 0) -> dict:
    """{group: (number, sum, sum of products) of its parts' features}, from up to SAMPLE films of each.
    group: "hospital/label" for each film of the store, "" for films to leave out."""
    rng, rows = np.random.default_rng(seed), {}
    for g in sorted(set(group) - {""}):
        films = np.flatnonzero(group == g)
        rows[g] = np.sort(rng.choice(films, min(SAMPLE, len(films)), replace=False))
    out = {g: [0, 0.0, 0.0] for g in rows}
    for at, parts in store.blocks():
        for g, r in rows.items():
            here = r[(r >= at) & (r < at + len(parts))] - at
            if len(here):
                x = parts[here].flatten(0, 1).double()
                for i, value in enumerate((len(x), x.sum(0).numpy(), (x.T @ x).numpy())):
                    out[g][i] += value
    return out


def main_directions(moments: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Weights (768 x DIRECTIONS) and offsets that turn a part's features into its place along the main
    directions. Every hospital counts the same, and so does each class within it. The scale of a
    feature has a floor at the median scale, as in scripts/linear_probe.py."""
    hospitals = {}
    for g, (n, total, products) in moments.items():
        hospitals.setdefault(g.rsplit("/", 1)[0], []).append((total / n, products / n))
    mean, products = (np.mean([np.mean([c[i] for c in classes], 0) for classes in hospitals.values()], 0) for i in (0, 1))
    cov = products - np.outer(mean, mean)
    sd = np.sqrt(np.diag(cov))
    sd = np.maximum(sd, np.median(sd))
    directions = np.linalg.eigh(cov / np.outer(sd, sd))[1][:, ::-1][:, :DIRECTIONS]
    weights = directions / sd[:, None] / DIRECTIONS ** 0.5
    return torch.from_numpy(weights).float(), torch.from_numpy(mean @ weights).float()


@torch.inference_mode()
def project(store: Store, directions) -> torch.Tensor:
    """films x parts x DIRECTIONS"""
    weights, offset = directions
    return torch.cat([parts @ weights - offset for _, parts in store.blocks()])


def film_weights(group: np.ndarray) -> np.ndarray:
    """Weights with mean 1: TB and other films count half each, and within a class every hospital the same."""
    label = np.array([g.rsplit("/", 1)[1] for g in group])
    films = pd.Series(group).map(pd.Series(group).value_counts()).to_numpy()
    hospitals = pd.Series(label).map(pd.Series(np.unique(group)).str.rsplit("/", n=1).str[1].value_counts()).to_numpy()
    return len(group) / (len(np.unique(label)) * hospitals * films)


def pool(parts: torch.Tensor) -> torch.Tensor:
    return torch.logsumexp(parts, 1) - np.log(parts.shape[1])


def fit_parts(X: torch.Tensor, y: np.ndarray, weight: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """The linear layer (weights along the directions, bias): logistic regression on the films' pooled part scores."""
    y, weight = torch.as_tensor(y, dtype=torch.float32), torch.as_tensor(weight, dtype=torch.float32)
    w, b = torch.zeros(X.shape[2], requires_grad=True), torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=STEPS, history_size=20, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        errors = torch.nn.functional.binary_cross_entropy_with_logits(pool(X @ w + b), y, weight)
        total = errors + L2 / 2 * w @ w
        total.backward()
        return total

    opt.step(loss)
    return w.detach(), b.detach()


def film_scores(X: torch.Tensor, layer) -> np.ndarray:
    return pool(X @ layer[0] + layer[1]).numpy().astype(np.float64)


# ---- cut-off and probability scale, from films the scoring model had not seen --------------------

def probability_scale(group: np.ndarray, y: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """scale, shift: 1 / (1 + exp(-(scale * score + shift))) is the chance of TB if half the films had it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        fit = LogisticRegression(C=1e6).fit(scores[:, None], y, sample_weight=film_weights(group))
    return float(fit.coef_[0, 0]), float(fit.intercept_[0])


def cut_off(hospital: np.ndarray, y: np.ndarray, scores: np.ndarray, sensitivity: float) -> float:
    """The highest cut-off that finds this share of the TB films, as a mean over the hospitals."""
    tb = [np.sort(scores[(hospital == h) & (y == 1)]) for h in np.unique(hospital[y == 1])]
    found = lambda c: np.mean([1 - np.searchsorted(s, c) / len(s) for s in tb])
    return float(max(c for c in np.concatenate(tb) if found(c) >= sensitivity))


def both_classes(hospital: np.ndarray, y: np.ndarray) -> list[str]:
    return [h for h in np.unique(hospital) if len(np.unique(y[hospital == h])) == 2]


def unseen_scores(X, hospital: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scores of the films of every hospital with both classes, from a layer fitted without that
    hospital, and the rows they belong to."""
    rows, scores = [], []
    for h in both_classes(hospital, y):
        train, test = np.flatnonzero(hospital != h), np.flatnonzero(hospital == h)
        layer = fit_parts(X[train], y[train], film_weights(groups(hospital[train], y[train])))
        rows.append(test)
        scores.append(film_scores(X[test], layer))
    return np.concatenate(rows), np.concatenate(scores)


def groups(hospital, y) -> np.ndarray:
    return np.array([f"{h}/{int(label)}" for h, label in zip(hospital, y)])


# ---- commands ----------------------------------------------------------------------------------

def fit(manifest: str, out: Path, sensitivity: float) -> None:
    films = pd.read_csv(manifest)
    films = films[films.split.isin(["train", "val"])].drop_duplicates("filepath").set_index("filepath")
    store = Store(only=set(films.index))
    if missing := len(films) - len(store.paths):
        sys.exit(f"{missing} films have no features yet: run the features step first")
    df = films.loc[store.paths]
    split, hospital, y = df.split.to_numpy(), df.source.replace(SAME_HOSPITAL).to_numpy(), df.label.to_numpy()
    train = np.flatnonzero(split == "train")
    group = np.full(len(df), "", object)
    group[train] = groups(hospital[train], y[train])

    directions = main_directions(moments(store, group.astype(str)))
    X = project(store, directions)
    w, b = fit_parts(X[train], y[train], film_weights(group[train].astype(str)))

    rows, scores = unseen_scores(X[train], hospital[train], y[train])
    rows = train[rows]
    scale, shift = probability_scale(group[rows].astype(str), y[rows], scores)
    cuts = {aim: cut_off(hospital[rows], y[rows], scores, aim) for aim in sorted({*AIMS, sensitivity})}
    thresholds = {aim: 1 / (1 + np.exp(-(scale * cut + shift))) for aim, cut in cuts.items()}
    threshold = thresholds[sensitivity]

    val = np.flatnonzero(split == "val")
    val_auc = roc_auc_score(y[val], film_scores(X[val], (w, b)))
    print(f"validation AUC {val_auc:.4f}, cut-off {threshold:.4f}")

    model = build_model(ARCH).eval()
    with torch.no_grad():
        model.classifier.part.weight[0] = directions[0] @ w
        model.classifier.part.bias[0] = b - directions[1] @ w
        model.classifier.scale.fill_(scale)
        model.classifier.shift.fill_(shift)
    out.mkdir(parents=True, exist_ok=True)
    # RAD-DINO in half precision: half the size, and no film's score changes by more than 0.001
    torch.save({k: v.half() if k.startswith("encoder.") else v for k, v in model.state_dict().items()}, out / "best_model.pt")
    (out / "config.json").write_text(json.dumps({
        "architecture": ARCH, "triage_threshold": threshold, "target_sensitivity": sensitivity,
        "thresholds": thresholds,  # one for every aim a site can choose (src/recalibrate.py)
        "training": {"method": "part_probe", "directions": DIRECTIONS, "l2": L2, "val_auc": val_auc, "manifest": manifest,
                     "n_train": len(train), "cut_off_from_unseen": both_classes(hospital[train], y[train]),
                     "sources": df.source.iloc[train].value_counts().to_dict()}}, indent=2))
    print(f"Saved {out}. Next: scripts/evaluate_model.py --ckpt-dir {out.as_posix()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["features", "fit"])
    ap.add_argument("--manifest", default=FILM_SETS[0])
    ap.add_argument("--out", type=Path, default=Path("models/candidates/rad_dino"))
    ap.add_argument("--target-sensitivity", type=float, default=0.95)
    args = ap.parse_args()
    if args.step == "features":
        make_features(pd.concat(pd.read_csv(p) for p in FILM_SETS).filepath.tolist())
    else:
        fit(args.manifest, args.out, args.target_sensitivity)


if __name__ == "__main__":
    main()
