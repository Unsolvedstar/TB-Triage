"""
Fit the OOD detector on in-distribution (training-source) films and report how
it separates unseen external sources.

    python scripts/fit_ood.py --n-fit 500 --n-eval 150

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

from src.dataset import build_transforms
from src.infer import load_model_and_config
from src.lung_crop import load_segmentation_model
from src.ood import extract_features, fit_ood, mahalanobis, save_stats, summarize

MANIFEST = "data/processed/manifest.csv"
EXTERNAL = {
    "pakistan": "data/processed/pakistan_eval_manifest.csv",
    "montgomery": "data/processed/montgomery_eval_manifest.csv",
}


@torch.no_grad()
def features_for(paths, model, config, transform, device):
    out = []
    for p in tqdm(paths, leave=False):
        x = transform(Image.open(p).convert("RGB")).unsqueeze(0).to(device)
        out.append(extract_features(model, config["architecture"], x).cpu().numpy()[0])
    return np.stack(out)


def sample(df, n, seed):
    return df.sample(min(n, len(df)), random_state=seed)["filepath"].tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-fit", type=int, default=500)
    ap.add_argument("--n-eval", type=int, default=150)
    ap.add_argument("--percentile", type=float, default=99.0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_model_and_config(device)
    try:
        seg_model, seg_config = load_segmentation_model(device)
    except FileNotFoundError:
        seg_model, seg_config = None, None
    transform = build_transforms(train=False, seg_model=seg_model, seg_config=seg_config, device=device)

    df = pd.read_csv(MANIFEST)
    fit_feats = features_for(sample(df[df.split == "train"], args.n_fit, 0), model, config, transform, device)
    val_feats = features_for(sample(df[df.split == "val"], args.n_eval, 1), model, config, transform, device)
    stats = fit_ood(fit_feats, val_feats, args.percentile)
    save_stats(stats)
    print(f"Saved models/ood_stats.npz (threshold={float(stats['threshold']):.2f})")

    test_feats = features_for(sample(df[df.split == "test"], args.n_eval, 2), model, config, transform, device)
    print("in-distribution test:", summarize(mahalanobis(test_feats, stats), stats))
    for name, path in EXTERNAL.items():
        if not Path(path).exists():
            continue
        ext = pd.read_csv(path)
        feats = features_for(sample(ext, args.n_eval, 3), model, config, transform, device)
        print(f"{name}:", summarize(mahalanobis(feats, stats), stats))


if __name__ == "__main__":
    main()
