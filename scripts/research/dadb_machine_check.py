"""
Check: is sharpness why v2/v2.1 flag most normals from the New Delhi "DB" machine?

Among DB non-TB films the v2.x score rises with sharpness (README, research 6).
If sharpness were the cause, softening the films should lower the scores. Each of
the 122 DB films is scored as received and after:

  * blur sigma 0.6 / 1.0 px (at 512): brings normals to DA's sharpness and below
  * gamma 0.6 / 1.6: a different 8-bit mapping of the raw 12-bit DICOM data

through the full app pipeline, by v1 and every probe in sharpness_stress.PROBES.
Sharpness is sharpness_by_class.high_frequency's measure. DA/DB has been looked
at during development, so this is a diagnosis, not a test.

    python scripts/research/dadb_machine_check.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from sharpness_stress import PROBES, V1, head
from shortcut_stress import model_input
from src.eval_cross_source import load_classifier
from src.film_transforms import REF_PX
from src.lung_crop import load_segmentation_model
from src.ood import extract_features


def _gray(im):
    return np.asarray(im.convert("L"), np.float32)


def blur(im, sigma_ref):
    a = _gray(im)
    a = cv2.GaussianBlur(a, (0, 0), sigma_ref * max(a.shape) / REF_PX)
    return Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8)).convert("RGB")


def gamma(im, g):
    a = _gray(im) / 255.0
    return Image.fromarray(np.clip(np.rint(255 * a ** g), 0, 255).astype(np.uint8)).convert("RGB")


VERSIONS = {
    "as received": lambda im: im,
    "blur 0.6": lambda im: blur(im, 0.6),
    "blur 1.0": lambda im: blur(im, 1.0),
    "gamma 0.6": lambda im: gamma(im, 0.6),
    "gamma 1.6": lambda im: gamma(im, 1.6),
}


def high_frequency(im) -> float:
    """sharpness_by_class.high_frequency on an image rather than a path."""
    a = np.asarray(im.convert("L").resize((512, 512), Image.BILINEAR), np.float32)
    c = a[96:416, 96:416]
    return float(np.abs(c - cv2.GaussianBlur(c, (0, 0), 1.5)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/dadb_eval_manifest.csv")
    ap.add_argument("--machine", default="db")
    ap.add_argument("--out-dir", default="outputs/research")
    args = ap.parse_args()

    device = torch.device("cpu")
    seg_model, seg_config = load_segmentation_model(device)
    backbone, _ = load_classifier(Path(PROBES["v2.1"]), "best_model.pt", "config.json", device)
    v1, v1_config = load_classifier(Path(V1[0]), V1[1], V1[2], device)
    heads = {name: head(d) for name, d in PROBES.items() if (Path(d) / "best_model.pt").exists()}
    t = v1_config["triage_threshold"]
    thresholds = {"v1": float(np.log(t / (1 - t))), **{n: thr for n, (_, thr) in heads.items()}}

    df = pd.read_csv(args.manifest)
    df = df[df.machine == args.machine].reset_index(drop=True)
    rows = []
    for i, f in df.iterrows():
        orig = Image.open(f.filepath).convert("RGB")
        ims = [fn(orig) for fn in VERSIONS.values()]
        x = torch.stack([model_input(im, seg_model, seg_config, device) for im in ims])
        with torch.no_grad():
            feats = extract_features(backbone, "densenet121_cxr", x).numpy()
            o = v1(x)
            v1_logit = (o[:, 1] - o[:, 0]).numpy()
        for j, (v, im) in enumerate(zip(VERSIONS, ims)):
            row = {"filepath": f.filepath, "label": f.label, "version": v, "sharpness": high_frequency(im),
                   "v1": float(v1_logit[j])}
            row.update({n: float(fn(feats[j:j + 1])[0]) for n, (fn, _) in heads.items()})
            rows.append(row)
        if i % 20 == 0:
            print(f"{i + 1}/{len(df)}", flush=True)

    scores = pd.DataFrame(rows)
    summary = []
    for v, g in scores.groupby("version", sort=False):
        y = g.label.to_numpy()
        row = {"version": v, "median_sharpness_non_tb": g.sharpness[y == 0].median()}
        for n, thr in thresholds.items():
            row[f"{n} auc"] = roc_auc_score(y, g[n])
            row[f"{n} non_tb_flagged"] = (g[n][y == 0] >= thr).mean()
        summary.append(row)
    summary = pd.DataFrame(summary).set_index("version")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / f"dadb_{args.machine}_check_scores.csv", index=False)
    summary.to_csv(out / f"dadb_{args.machine}_check.csv")
    with pd.option_context("display.width", 250):
        print(summary.T.round(3).to_string())


if __name__ == "__main__":
    main()
