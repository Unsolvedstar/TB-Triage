"""
Experiment: at what film resolution do the scores start to drift?

The same clean internal-test films as shortcut_stress.py (TBX11K, 512x512 originals)
are shrunk so their longer side is N px, then scored by v1, v2 and the deployed v2.1
through the full app pipeline. Sets the minimum size the app's quality check should accept.

    python scripts/research/resolution_curve.py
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
from sklearn.metrics import roc_auc_score

from shortcut_stress import MODELS, _shrink, films, model_input
from src.eval_cross_source import load_classifier
from src.lung_crop import load_segmentation_model

MODELS = {**MODELS, "v2.1": ("best_model.pt", "config.json")}  # v2.1: deployed
SIZES = [512, 448, 384, 320, 256, 192]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_v2.csv")
    ap.add_argument("--out-dir", default="outputs/research")
    ap.add_argument("--per-class", type=int, default=99)
    args = ap.parse_args()

    device = torch.device("cpu")
    seg_model, seg_config = load_segmentation_model(device)
    models = {k: load_classifier(Path("models"), ck, cf, device) for k, (ck, cf) in MODELS.items()}
    df = films(args.manifest, args.per_class)

    rows = []
    for i, f in df.iterrows():
        orig = Image.open(f.filepath).convert("RGB")
        batch = torch.stack([model_input(_shrink(orig, n).convert("RGB") if n < max(orig.size) else orig,
                                         seg_model, seg_config, device) for n in SIZES])
        with torch.no_grad():
            for name, (model, _) in models.items():
                out = model(batch)
                rows += [{"filepath": f.filepath, "label": f.label, "model": name, "size": n,
                          "logit": float(l)} for n, l in zip(SIZES, (out[:, 1] - out[:, 0]).numpy())]
        if i % 40 == 0:
            print(f"{i + 1}/{len(df)}", flush=True)

    scores = pd.DataFrame(rows)
    summary = []
    for name, (_, config) in models.items():
        t = config["triage_threshold"]
        thr = np.log(t / (1 - t))
        g = scores[scores.model == name]
        wide = g.pivot(index=["filepath", "label"], columns="size", values="logit").reset_index()
        y = wide.label.to_numpy()
        ref = wide[max(SIZES)].to_numpy()
        gap = ref[y == 1].mean() - ref[y == 0].mean()
        for n in SIZES:
            x = wide[n].to_numpy()
            summary.append({"model": name, "longest_side_px": n, "auc": roc_auc_score(y, x),
                            "shift_non_tb": ((x - ref)[y == 0] / gap).mean(),
                            "non_tb_flagged": (x[y == 0] >= thr).mean(),
                            "tb_flagged": (x[y == 1] >= thr).mean()})
    s = pd.DataFrame(summary)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "resolution_curve_scores.csv", index=False)
    s.to_csv(out / "resolution_curve.csv", index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
