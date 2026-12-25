"""
Fit the OOD detector on in-distribution (training-source) films and report how
it separates unseen external sources.

    python scripts/fit_ood.py --manifest data/processed/manifest_v3.csv --n-fit 2000 --n-eval 400    # v3
    python scripts/fit_ood.py --manifest data/processed/manifest_v2.csv \
        --cache-dir data/cache/lungcrop_clahe_224        # v2 and v2.1, preprocessed cache

v3's features are kept from its training (scripts/rad_dino_probe.py), so that takes seconds.

Writes models/ood_stats.npz. Prints the fraction of films flagged unfamiliar for
the in-distribution test split and for the Pakistan / Montgomery external sets,
so the claim in the README is measured rather than assumed.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from scripts.rad_dino_probe import stored_films
from src.dataset import build_transforms
from src.infer import load_model_and_config
from src.lung_crop import load_segmentation_model
from src.ood import extract_features, fit_ood, mahalanobis, save_stats, summarize
from src.preprocess_cache import cache_path

MANIFEST = "data/processed/manifest.csv"
EXTERNAL = {
    "pakistan": "data/processed/pakistan_eval_manifest.csv",
    "montgomery": "data/processed/montgomery_eval_manifest.csv",
    "india_dadb": "data/processed/dadb_eval_manifest.csv",
}


@torch.no_grad()
def features_for(paths, model, config, transform, device, cache_dir=None):
    out = []
    for p in tqdm(paths, leave=False):
        src = cache_path(p, cache_dir) if cache_dir else p
        x = transform(Image.open(src).convert("RGB")).unsqueeze(0).to(device)
        out.append(extract_features(model, config["architecture"], x).cpu().numpy()[0])
    return np.stack(out)


def sample(df, n, seed):
    return df.sample(min(n, len(df)), random_state=seed)["filepath"].tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-fit", type=int, default=500)
    ap.add_argument("--n-eval", type=int, default=150)
    ap.add_argument("--percentile", type=float, default=99.0)
    ap.add_argument("--manifest", default=MANIFEST, help="training manifest the model was fitted on")
    ap.add_argument("--cache-dir", default=None,
                    help="read lung-cropped films from this preprocess cache instead of re-segmenting")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_model_and_config(device)
    if args.cache_dir:
        transform = build_transforms(train=False, cached=True)
    else:
        try:
            seg_model, seg_config = load_segmentation_model(device)
        except FileNotFoundError:
            seg_model, seg_config = None, None
        transform = build_transforms(train=False, seg_model=seg_model, seg_config=seg_config, device=device)
    if config["architecture"] == "rad_dino":
        feats = lambda paths: stored_films(paths).film_features()  # noqa: E731
    else:
        feats = lambda paths: features_for(paths, model, config, transform, device, args.cache_dir)  # noqa: E731

    df = pd.read_csv(args.manifest)
    fit_feats = feats(sample(df[df.split == "train"], args.n_fit, 0))
    val_feats = feats(sample(df[df.split == "val"], args.n_eval, 1))
    stats = fit_ood(fit_feats, val_feats, args.percentile)
    save_stats(stats)
    print(f"Saved models/ood_stats.npz (threshold={float(stats['threshold']):.2f})")

    test_feats = feats(sample(df[df.split == "test"], args.n_eval, 2))
    print("in-distribution test:", summarize(mahalanobis(test_feats, stats), stats))
    for name, path in EXTERNAL.items():
        if not Path(path).exists():
            continue
        ext = pd.read_csv(path)
        ext_feats = feats(sample(ext, args.n_eval, 3))
        print(f"{name}:", summarize(mahalanobis(ext_feats, stats), stats))


if __name__ == "__main__":
    main()
