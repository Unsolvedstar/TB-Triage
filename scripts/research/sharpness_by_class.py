"""
Check: within each training source, are TB films sharper or softer than non-TB films?

If one class is systematically softer, blur alone predicts the label there and a
model can learn "blurry = TB" (or the reverse). Sharpness = mean absolute
difference between the central chest region and a Gaussian-blurred copy, on films
resized to 512 px. Reports AUC of "softer = TB" per source (0.5 = no difference).

    python scripts/research/sharpness_by_class.py
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score


def high_frequency(path: str) -> float:
    a = np.asarray(Image.open(path).convert("L").resize((512, 512), Image.BILINEAR), np.float32)
    c = a[96:416, 96:416]
    return float(np.abs(c - cv2.GaussianBlur(c, (0, 0), 1.5)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_v2.csv")
    ap.add_argument("--per-class", type=int, default=250)
    ap.add_argument("--out", default="outputs/research/sharpness_by_class.csv")
    args = ap.parse_args()

    m = pd.read_csv(args.manifest)
    rows = []
    for src, d in m[m.split == "train"].groupby("source"):
        d = pd.concat([g.sample(min(len(g), args.per_class), random_state=0) for _, g in d.groupby("label")])
        hf = np.array([high_frequency(p) for p in d.filepath])
        y = d.label.to_numpy()
        rows.append({"source": src, "films": len(d), "tb": int(y.sum()),
                     "median_sharpness_non_tb": float(np.median(hf[y == 0])) if (y == 0).any() else np.nan,
                     "median_sharpness_tb": float(np.median(hf[y == 1])) if (y == 1).any() else np.nan,
                     "auc_softer_means_tb": roc_auc_score(y, -hf) if 0 < y.sum() < len(y) else np.nan})
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
