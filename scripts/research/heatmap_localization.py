"""
Experiment: do the heatmaps the app shows point at the disease?

TBX11K gives radiologist-drawn boxes around TB lesions. For every TB film in
our val + test splits (never used to fit model weights) this runs the app's own
analysis (src/infer.analyze_image: lung crop, score, heatmap),
places the heatmap back on the film exactly as the viewer does, and measures:

  hit        the heatmap's peak lies inside a lesion box ("pointing game"). Where several
             points are equally hot, the share of them that does
  energy     share of the heatmap's total weight that falls inside lesion boxes
  baseline   share of the model's field of view covered by lesion boxes, i.e. what a
             heatmap with no information (uniform, or a random peak) would score
  shown      share of the film's lesion boxes that have any visible colour in them

Also reports how often each model flags active vs latent TB at its threshold.
The deployed model (v3) and the earlier ones are measured.

    python scripts/research/heatmap_localization.py
"""
import argparse
import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.eval_cross_source import load_classifier
from src import gradcam
from src.gradcam import cam_on_film, heatmap_rgba
from src.infer import analyze_image
from src.lung_crop import load_segmentation_model

MODELS = {
    "v1": ("best_model_augmented_shenzhen.pt", "config_augmented_shenzhen.json"),
    "v2": ("best_model_v2.pt", "config_v2.json"),
    "v2.1": ("best_model_v2.1.pt", "config_v2.1.json"),  # v2 + low-resolution training copies
    "v3": ("best_model.pt", "config.json"),  # deployed
}


VISIBLE = 0.2  # heatmap_rgba draws nothing up to here

# Grad-CAM targets for the DenseNets. 'last_conv' (the last dense layer's 3x3 conv:
# 32 of the 1,024 channels the classifier reads) was the app's layer until this
# experiment; the app now uses 'norm5'.
CAM_LAYERS = {
    "app": None,
    "last_conv": lambda model, arch: model.features.denseblock4.denselayer16.conv2,
    "norm5": lambda model, arch: model.features.norm5,  # all 1,024 channels the classifier pools
}


def tbx11k_boxes(data_csv: Path) -> pd.DataFrame:
    """One row per TB image: list of (x0, y0, x1, y1) boxes and its TB type (active / latent / both)."""
    d = pd.read_csv(data_csv)
    d = d[d.target == "tb"].copy()
    d["box"] = d.bbox.map(lambda s: (lambda b: (b["xmin"], b["ymin"], b["xmin"] + b["width"], b["ymin"] + b["height"]))(
        ast.literal_eval(s)))
    g = d.groupby("fname")
    types = g.tb_type.agg(lambda s: "both" if s.nunique() > 1 else s.iloc[0].replace("_tb", ""))
    return pd.DataFrame({"boxes": g.box.agg(list), "tb_type": types}).reset_index()


def box_mask(boxes, size) -> np.ndarray:
    width, height = size
    m = np.zeros((height, width), bool)
    for x0, y0, x1, y1 in boxes:
        m[max(0, int(y0)):min(height, int(np.ceil(y1))), max(0, int(x0)):min(width, int(np.ceil(x1)))] = True
    return m


def localization(full_cam: np.ndarray, lesion: np.ndarray, region: np.ndarray) -> dict:
    """Pointing-game hit, heatmap energy inside lesions, and the no-information baseline."""
    cam = np.where(region, full_cam, 0.0)
    total = cam.sum()
    in_view = lesion & region
    return {
        "hit": float(lesion[cam == cam.max()].mean()) if total > 0 else 0.0,
        "energy": float(cam[in_view].sum() / total) if total > 0 else np.nan,
        "baseline": float(in_view.sum() / max(1, region.sum())),
        "lesion_in_view": float(in_view.sum() / max(1, lesion.sum())),
    }


def lesions_shown(full_cam: np.ndarray, boxes, size) -> float:
    """Share of the lesion boxes in which the app draws any colour."""
    return float(np.mean([full_cam[box_mask([b], size)].max(initial=0) > VISIBLE for b in boxes]))


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x))).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def figure(examples, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    names = list(MODELS)
    fig, axes = plt.subplots(len(names), len(examples), figsize=(2.3 * len(examples), 2.5 * len(names)))
    for j, ex in enumerate(examples):
        for i, name in enumerate(names):
            ax = axes[i, j]
            ax.imshow(ex["film"], cmap="gray")
            ax.imshow(heatmap_rgba(ex[name]["cam"], ex[name]["box"], ex["film"].shape[::-1]))
            for x0, y0, x1, y1 in ex["boxes"]:
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.6, ls="--"))
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{name}: score {ex[name]['p']:.2f}", fontsize=8.5, loc="left")
    fig.text(0.01, 0.005, "Dashed white: radiologist's lesion box (TBX11K). Colour: TB heatmap shown in the app.",
             fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_v2.csv")
    ap.add_argument("--out-dir", default="outputs/research")
    ap.add_argument("--limit", type=int, help="first N films only (smoke test)")
    ap.add_argument("--layer", choices=sorted(CAM_LAYERS), default="app",
                    help="the DenseNets' Grad-CAM target layer: 'app' is whatever src/gradcam.py uses today")
    args = ap.parse_args()
    if args.layer != "app":
        gradcam.get_target_layer = CAM_LAYERS[args.layer]
    tag = "" if args.layer == "app" else f"_{args.layer}"

    root = Path(json.loads(Path("data/raw/tbx11k_dataset_path.json").read_text())["dataset_root"])
    boxes = tbx11k_boxes(next(root.rglob("data.csv")))
    m = pd.read_csv(args.manifest)
    films = m[(m.source == "tbx11k") & (m.label == 1) & m.split.isin(["val", "test"])].copy()
    films["fname"] = films.filepath.map(lambda p: Path(p).name)
    films = films.merge(boxes, on="fname", how="inner").sort_values("fname").reset_index(drop=True)
    if args.limit:
        films = films.head(args.limit)

    device = torch.device("cpu")
    seg_model, seg_config = load_segmentation_model(device)
    models = {k: load_classifier(Path("models"), ck, cf, device) for k, (ck, cf) in MODELS.items()}

    rows, examples = [], []
    for i, f in films.iterrows():
        pil = Image.open(f.filepath).convert("RGB")
        lesion = box_mask(f.boxes, pil.size)
        ex = {"film": np.asarray(pil.convert("L")), "boxes": f.boxes}
        for name, (model, config) in models.items():
            r = analyze_image(pil, model, config, device, seg_model, seg_config)
            full = cam_on_film(r["cam"], r["box"], pil.size)
            region = box_mask([r["box"]], pil.size)
            rows.append({"fname": f.fname, "split": f.split, "tb_type": f.tb_type, "model": name,
                         "prob": r["tb_probability"], "flagged": r["tb_probability"] >= config["triage_threshold"],
                         **localization(full, lesion, region), "shown": lesions_shown(full, f.boxes, pil.size)})
            ex[name] = {"cam": r["cam"], "box": r["box"], "p": r["tb_probability"]}
        if f.split == "test" and len(examples) < 6:
            examples.append(ex)
        if i % 25 == 0:
            print(f"{i + 1}/{len(films)}", flush=True)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"heatmap_localization_films{tag}.csv", index=False)

    summary = []
    for (name, group), g in [((n, "all"), d) for n, d in df.groupby("model")] + \
                            [((n, t), d) for (n, t), d in df.groupby(["model", "tb_type"])]:
        summary.append({
            "model": name, "films": group, "n": len(g),
            "flagged": g.flagged.mean(),
            "hit_rate": g.hit.mean(), "hit_ci": boot_ci(g.hit),
            "random_peak_hit": g.baseline.mean(),
            "energy_in_lesion": g.energy.mean(), "energy_ci": boot_ci(g.energy.dropna()),
            "uniform_energy": g.baseline.mean(),
            "lesion_inside_crop": g.lesion_in_view.mean(),
            "lesions_shown": g.shown.mean(),
        })
    s = pd.DataFrame(summary)
    s.to_csv(out / f"heatmap_localization_summary{tag}.csv", index=False)
    figure(examples, out / f"heatmap_examples{tag}.png")
    with pd.option_context("display.width", 220):
        print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
