"""
Looks for the same film appearing on both sides of the train / evaluation
boundary, across every source in manifest_v2.csv and the external test sets.

Public TB datasets are re-packaged copies of each other (the Kaggle set's
"NLM" portion, TBX11K's Chinese hospitals, the raw Shenzhen set), so a film can
reach the test split under a different name, size and crop. File hashes miss
that. This compares the cached lung crops (src/preprocess_cache.py) instead:
each film is cropped to its own lung fields first, so re-sizing and re-framing
mostly cancel out. Every val / test / external film is matched against every
training film by normalised cross-correlation of 64x64 thumbnails.

    python scripts/check_split_overlap.py            # after src.preprocess_cache

A re-encoded copy of a film scores 0.99-1.00. Repeat films of the same
patient (Belarus and RSNA have several per patient) were seen, on visual
check, down to about 0.92, where different patients start to appear. Most
different-patient pairs score below 0.92. The default cutoff is therefore 0.92:
it drops a few genuinely distinct films from evaluation to avoid keeping repeat
films. The public sets carry no patient IDs, so same-patient repeats below
the cutoff cannot be ruled out.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.preprocess_cache import CACHE_DIR, cache_path

EXTERNAL = {
    "montgomery": "data/processed/montgomery_eval_manifest.csv",
    "pakistan": "data/processed/pakistan_eval_manifest.csv",
    "india_dadb": "data/processed/dadb_eval_manifest.csv",
}
SIZE = 64


def thumbnails(paths, cache_dir) -> np.ndarray:
    out = np.empty((len(paths), SIZE * SIZE), np.float32)
    for i, p in enumerate(tqdm(paths, leave=False, mininterval=5)):
        a = np.asarray(Image.open(cache_path(p, cache_dir)).convert("L").resize((SIZE, SIZE), Image.BILINEAR),
                       np.float32).ravel()
        a -= a.mean()
        out[i] = a / (np.linalg.norm(a) + 1e-6)
    return out


def best_matches(queries: np.ndarray, reference: np.ndarray, chunk: int = 2048):
    best = np.empty(len(queries), np.float32)
    idx = np.empty(len(queries), np.int64)
    for s in range(0, len(queries), chunk):
        sim = queries[s:s + chunk] @ reference.T
        idx[s:s + chunk] = sim.argmax(1)
        best[s:s + chunk] = sim.max(1)
    return best, idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_v2.csv")
    ap.add_argument("--cache-dir", default=str(CACHE_DIR))
    ap.add_argument("--threshold", type=float, default=0.92)
    ap.add_argument("--out", default="outputs/split_overlap.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    train = df[df.split == "train"].reset_index(drop=True)
    evals = [df[df.split != "train"].assign(set=lambda d: d.split)]
    for name, path in EXTERNAL.items():
        if Path(path).exists():
            evals.append(pd.read_csv(path).assign(set=name, source=name))
    evals = pd.concat(evals, ignore_index=True)

    print(f"{len(train)} training films vs {len(evals)} evaluation films")
    best, idx = best_matches(thumbnails(evals.filepath, args.cache_dir), thumbnails(train.filepath, args.cache_dir))
    evals["best_ncc"] = best
    evals["train_match"] = train.filepath.values[idx]
    evals["train_match_source"] = train.source.values[idx]

    print(f"\nBest match against the training split (NCC of lung-crop thumbnails); flagged at >= {args.threshold}")
    rows = []
    for (s, src), g in evals.groupby(["set", "source"]):
        q = np.quantile(g.best_ncc, [0.5, 0.99, 1.0])
        n_dup = int((g.best_ncc >= args.threshold).sum())
        rows.append((s, src, len(g), *np.round(q, 3), n_dup))
    print(pd.DataFrame(rows, columns=["set", "source", "films", "median", "p99", "max", "flagged"]).to_string(index=False))

    flagged = evals[evals.best_ncc >= args.threshold].sort_values("best_ncc", ascending=False)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # scripts/build_training_manifest.py drops the films listed in this file. Run on a manifest
    # that already excludes them, this check finds fewer, and overwriting would let them back in.
    if out.exists() and len(flagged) < len(pd.read_csv(out)):
        print(f"\n{out} lists more films than this run found (this manifest already excludes them); kept it.")
        out = out.with_name(out.stem + "_latest.csv")
    flagged[["set", "source", "filepath", "label", "train_match", "train_match_source", "best_ncc"]].to_csv(out, index=False)
    print(f"\n{len(flagged)} possible duplicates written to {out}")


if __name__ == "__main__":
    main()
