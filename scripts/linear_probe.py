"""
Frozen-backbone linear probe: the fast way to compare backbones on CPU.

Extracts globally pooled penultimate features once per image (stored in
data/cache/features/<tag>.npz, so later runs only extract new images), fits a
logistic regression on the train split (C chosen on val AUC), tunes the triage
threshold on val, and reports internal and external-site metrics.

The fitted regression is folded into the network's final Linear layer and
saved as an ordinary checkpoint + config.json, so a probe model deploys
through src.infer / the app unchanged (Grad-CAM and the OOD detector included).

Usage:
    python scripts/linear_probe.py --arch densenet121_cxr --out models/candidates/cxr_probe
    python scripts/linear_probe.py --lowres-copies 1000 --out models/candidates/cxr_probe_lowres
    python scripts/linear_probe.py --lowres-copies 1000 --sharp-copies 1000 --out models/candidates/cxr_probe_sharp
    python scripts/linear_probe.py --arch densenet121 --checkpoint models/best_model.pt --tag v1_finetuned
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.dataset import FilmFormat, build_transforms
from src.evaluation import score_report, summary_line
from src.model import build_model
from src.ood import extract_features
from src.film_transforms import SHARPEN_AMOUNT, SHARPEN_SIGMA_REF, film_rng, random_sharpen, shrink
from src.preprocess_cache import CACHE_DIR, cache_path
from src.train import EXTERNAL_SETS as EXTERNAL
from src.train import find_threshold_for_target_sensitivity

FEATURE_DIR = Path("data/cache/features")


class CachedImages(Dataset):
    def __init__(self, paths, cache_dir, fmt: FilmFormat = FilmFormat()):
        self.paths, self.cache_dir = list(paths), cache_dir
        self.transform = build_transforms(train=False, cached=True, fmt=fmt)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        return self.transform(Image.open(cache_path(self.paths[i], self.cache_dir)).convert("RGB"))


@torch.no_grad()
def extract(paths, model, arch, cache_dir, batch_size=64, workers=4) -> np.ndarray:
    loader = DataLoader(CachedImages(paths, cache_dir), batch_size=batch_size, num_workers=workers)
    out = []
    for x in tqdm(loader, desc="features"):
        out.append(extract_features(model, arch, x).numpy().astype(np.float32))
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


def cached_features(paths, model, arch, tag, cache_dir) -> np.ndarray:
    """Features for `paths`, reusing data/cache/features/<tag>.npz and extracting only what is missing."""
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    store_path = FEATURE_DIR / f"{tag}.npz"
    store: dict = {}
    if store_path.exists():
        with np.load(store_path, allow_pickle=False) as z:
            store = dict(zip(z["paths"].tolist(), z["feats"]))
    missing = [p for p in dict.fromkeys(paths) if p not in store]
    if missing:
        feats = extract(missing, model, arch, cache_dir)
        store.update(zip(missing, feats))
        keys = list(store)
        np.savez(store_path, paths=np.array(keys), feats=np.stack([store[k] for k in keys]))
    return np.stack([store[p] for p in paths])


# Altered training copies: (feature-store suffix, film change, seed for picking the films).
# Each film's copy goes through the full app pipeline (lung crop on the altered film, CLAHE, resize).
#  * down256: some sources' TB films are much softer than their normals, so blur alone predicts TB
#    there and a probe learns it: v2 flagged 73% of non-TB test films once shrunk to 256 px
#    (scripts/research/source_mix_probe.py).
#  * sharp: in TBX11K and Shenzhen the TB films are the sharper ones, and v2.1 ranks sharpened
#    films no better than chance (scripts/research/sharpness_stress.py). Random unsharp masks,
#    src/film_transforms.py. (This does not fix the New Delhi "DB" machine: README, research 7.)
# Labelled copies of both classes make the cue useless for telling them apart; --match-prevalence
# also keeps the altered look itself from counting as TB evidence.
COPIES = {
    "lowres": ("down256", lambda img, path: shrink(img, 256).convert("RGB"), 0),
    "sharp": ("sharp", lambda img, path: random_sharpen(img, film_rng(path)), 1),
}


@torch.no_grad()
def copy_features(train: pd.DataFrame, per_class: int, model, arch, tag, kind: str):
    """Features of altered copies (COPIES[kind]) of `per_class` TB and `per_class` non-TB training
    films, cached in data/cache/features/<tag>_<suffix>.npz. Returns (features, labels)."""
    from PIL import Image
    from torchvision import transforms as T

    from src.dataset import IMG_SIZE, preprocess_with_box
    from src.lung_crop import load_segmentation_model

    suffix, alter, seed = COPIES[kind]
    pick = pd.concat([g.sample(per_class, random_state=seed) for _, g in train.groupby("label")])
    store_path = FEATURE_DIR / f"{tag}_{suffix}.npz"
    store: dict = {}
    if store_path.exists():
        with np.load(store_path, allow_pickle=False) as z:
            store = dict(zip(z["paths"].tolist(), z["feats"]))
    missing = [p for p in pick["filepath"] if p not in store]
    if missing:
        seg_model, seg_config = load_segmentation_model(torch.device("cpu"))
        transform = build_transforms(train=False, cached=True)
        for i in tqdm(range(0, len(missing), 32), desc=f"{kind} copies"):
            batch = []
            for path in missing[i:i + 32]:
                altered = alter(Image.open(path).convert("RGB"), path)
                pre, _ = preprocess_with_box(altered, seg_model, seg_config, torch.device("cpu"))
                batch.append(transform(T.Resize((IMG_SIZE, IMG_SIZE))(pre)))
            store.update(zip(missing[i:i + 32], extract_features(model, arch, torch.stack(batch)).numpy()))
        keys = list(store)
        np.savez(store_path, paths=np.array(keys), feats=np.stack([store[k] for k in keys]))
    return np.stack([store[p] for p in pick["filepath"]]), pick["label"].to_numpy()


def prevalence_weights(y_copies: np.ndarray, tb_share: float) -> np.ndarray:
    """Sample weights for one kind of altered copy, so that their weighted TB share is `tb_share`
    (the training films') and their total weight is unchanged.

    The copies are half TB but the training films are ~14% TB. Unweighted (as in v2.1), the altered
    look itself becomes evidence of TB and lifts every altered film's score: v2.1 flags 47% of
    256-px validation normals (scripts/research/sharpness_stress.py)."""
    p = float(np.mean(y_copies))
    return np.where(y_copies == 1, tb_share / p, (1 - tb_share) / (1 - p))


def fold_into_classifier(model, arch, scaler: StandardScaler, clf: LogisticRegression):
    """softmax([0, w.x' + b])[1] == sigmoid(w.x' + b) with x' = (x - mu) / sigma folded into the layer."""
    w = clf.coef_[0] / scaler.scale_
    b = clf.intercept_[0] - float((clf.coef_[0] * scaler.mean_ / scaler.scale_).sum())
    head = model.classifier if arch != "resnet18" else model.fc
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        head.weight[1] = torch.tensor(w, dtype=head.weight.dtype)
        head.bias[1] = float(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_v2.csv")
    ap.add_argument("--arch", default="densenet121_cxr")
    ap.add_argument("--checkpoint", help="Start from a trained checkpoint instead of the pretrained backbone")
    ap.add_argument("--tag", help="Feature-store name (default: arch, or arch + checkpoint stem)")
    ap.add_argument("--cache-dir", default=str(CACHE_DIR))
    ap.add_argument("--target-sensitivity", type=float, default=0.95)
    ap.add_argument("--out", help="Write a deployable checkpoint + config.json + model_card.json here")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--lowres-copies", type=int, default=0, metavar="N",
                    help="also train on 256-px copies of N TB and N non-TB training films (resolution robustness)")
    ap.add_argument("--sharp-copies", type=int, default=0, metavar="N",
                    help="also train on sharpened copies of N TB and N non-TB training films (sharpness robustness)")
    ap.add_argument("--match-prevalence", action="store_true",
                    help="weight each kind of copy so its TB share equals the training split's")
    ap.add_argument("--scale-floor", type=float, default=1.0,
                    help="floor each feature's sigma at this fraction of the median sigma (0 = plain standardisation)")
    args = ap.parse_args()

    torch.manual_seed(0)
    model = build_model(args.arch, pretrained=args.checkpoint is None)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    tag = args.tag or (args.arch + (f"__{Path(args.checkpoint).stem}" if args.checkpoint else ""))

    df = pd.read_csv(args.manifest)
    feats = cached_features(df["filepath"].tolist(), model, args.arch, tag, args.cache_dir)
    split = df["split"].to_numpy()
    y = df["label"].to_numpy()

    Ftr, ytr = feats[split == "train"], y[split == "train"]
    weights = np.ones(len(ytr))
    tb_share = float(ytr.mean())
    for kind, n in (("lowres", args.lowres_copies), ("sharp", args.sharp_copies)):
        if n:
            Faug, yaug = copy_features(df[split == "train"], n, model, args.arch, tag, kind)
            w = prevalence_weights(yaug, tb_share) if args.match_prevalence else np.ones(len(yaug))
            Ftr, ytr = np.concatenate([Ftr, Faug]), np.concatenate([ytr, yaug])
            weights = np.concatenate([weights, w])
            print(f"training on {len(Faug)} extra {kind} copies ({int(yaug.sum())} TB"
                  + (f", weighted to {tb_share:.1%} TB)" if args.match_prevalence else ")"))
    scaler = StandardScaler().fit(Ftr)
    # Many backbone features are almost constant on the training films (sigma ~ 0). Standardising them
    # divides by ~0, so the folded classifier gets weights in the millions: tiny feature shifts on another
    # site's films (or during fine-tuning) then swing the score wildly. Flooring sigma at a fraction of
    # the median sigma keeps the weights bounded; validation AUC is unchanged within noise.
    floor = args.scale_floor * float(np.median(scaler.scale_))
    n_floored = int((scaler.scale_ < floor).sum())
    scaler.scale_ = np.maximum(scaler.scale_, floor)
    print(f"sigma floor {floor:.4g} ({args.scale_floor} x median) applied to {n_floored} of {len(scaler.scale_)} features")
    Xtr, Xva = scaler.transform(Ftr), scaler.transform(feats[split == "val"])
    best = None
    for C in (0.003, 0.01, 0.03, 0.1, 0.3):
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Xtr, ytr, sample_weight=weights)
        auc = roc_auc_score(y[split == "val"], clf.predict_proba(Xva)[:, 1])
        print(f"C={C:<6} val AUC {auc:.4f}")
        if best is None or auc > best[0]:
            best = (auc, C, clf)
    val_auc, C, clf = best
    prob = lambda X: clf.predict_proba(scaler.transform(X))[:, 1]

    threshold = find_threshold_for_target_sensitivity(y[split == "val"], prob(feats[split == "val"]),
                                                      args.target_sensitivity)
    test = split == "test"
    reports = {"internal_test": score_report(y[test], prob(feats[test]), threshold, args.n_boot,
                                             subgroups=(df["source"] + "/" + df["subgroup"]).to_numpy()[test]
                                             if "subgroup" in df else None)}
    for name, path in EXTERNAL.items():
        if Path(path).exists():
            ext = pd.read_csv(path)
            ef = cached_features(ext["filepath"].tolist(), model, args.arch, tag, args.cache_dir)
            reports[name] = score_report(ext["label"].to_numpy(), prob(ef), threshold, args.n_boot)

    print(f"\n{tag}: C={C}, threshold {threshold:.4f} (val, target sens {args.target_sensitivity})")
    for name, r in reports.items():
        print(summary_line(name, r))

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        fold_into_classifier(model, args.arch, scaler, clf)
        torch.save(model.state_dict(), out / "best_model.pt")
        internal = reports["internal_test"]
        config = {
            "architecture": args.arch,
            "triage_threshold": threshold,
            "target_sensitivity": args.target_sensitivity,
            "test_auc": internal.get("auc"),
            "test_sensitivity_at_threshold": internal["sensitivity"],
            "test_specificity_at_threshold": internal["specificity"],
            "training": {"method": "linear_probe", "C": C, "val_auc": val_auc, "scale_floor": args.scale_floor,
                         "manifest": args.manifest,
                         "n_train": int((split == "train").sum()),
                         "lowres_copies": {"per_class": args.lowres_copies, "side_px": 256} if args.lowres_copies else None,
                         "sharp_copies": {"per_class": args.sharp_copies, "sigma_ref_px": list(SHARPEN_SIGMA_REF),
                                          "amount": list(SHARPEN_AMOUNT)} if args.sharp_copies else None,
                         "copies_match_prevalence": bool(args.match_prevalence),
                         "sources": df.loc[split == "train", "source"].value_counts().to_dict() if "source" in df else None},
        }
        (out / "config.json").write_text(json.dumps(config, indent=2))
        (out / "model_card.json").write_text(json.dumps(reports, indent=2))
        print(f"Saved deployable probe model to {out}")


if __name__ == "__main__":
    main()
