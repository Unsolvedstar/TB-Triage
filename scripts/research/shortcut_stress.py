"""
Experiment: does the TB score move when only the acquisition changes?

Clean digital films from the internal test set (TBX11K TB and TBX11K non-TB, so the
clean baseline has no source difference) are altered in ways that have nothing to
do with the patient: heavier compression, handwriting outside or over the lungs, a
lead marker, a dark border with a label, and a "photographed on a lightbox" look
(the Pakistan TB films look like that). Each altered film goes through the full app
pipeline (lung crop, border crop, CLAHE) and is scored by two models: v1 and v2 in the
first run, v2.1 and v3 in the second.

Reported per model and alteration:
  * mean change in logit for non-TB and TB films, as a share of the clean gap
    between the two classes (100% = enough to turn a typical normal into a typical TB);
  * non-TB films newly flagged / TB films newly missed at the model's threshold;
  * non-TB films flagged at the cut-off that finds 90% of the altered TB films, i.e. what
    a site with such films could reach with a cut-off of its own;
  * AUC when every film is altered, and "confound" AUCs when only the TB films
    (or only the non-TB films) are altered, which is how a source confound looks.

    python scripts/research/shortcut_stress.py [--quick]
    python scripts/research/shortcut_stress.py --models v2.1 v3
"""
import argparse
import io
import textwrap
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_auc_score

from src.dataset import FilmFormat, build_transforms, film_format
from src.eval_cross_source import load_classifier
from src.lung_crop import load_segmentation_model

# Models that the app no longer uses are read from their backups.
MODELS = {
    "v1": ("best_model_augmented_shenzhen.pt", "config_augmented_shenzhen.json"),
    "v2": ("best_model_v2.pt", "config_v2.json"),
    "v2.1": ("best_model_v2.1.pt", "config_v2.1.json"),
    "v3": ("best_model.pt", "config.json"),
}
HANDWRITING_FONTS = ["C:/Windows/Fonts/Inkfree.ttf", "C:/Windows/Fonts/segoepr.ttf"]
NOTE = ["Reg 4471/19", "12-03-2019", "PA view"]


def _font(px: int):
    for path in HANDWRITING_FONTS:
        try:
            return ImageFont.truetype(path, px)
        except OSError:
            continue
    return ImageFont.load_default(px)


def _jpeg(im: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    im.convert("L").save(buf, "JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def _shrink(im: Image.Image, longest: int) -> Image.Image:
    scale = longest / max(im.size)
    return im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.BILINEAR)


def low_res(im, rng):
    return _shrink(im, 256).convert("RGB")


def jpeg_full_size(im, rng):
    return _jpeg(im, 60)


def low_res_jpeg(im, rng):
    return _jpeg(_shrink(im, 256), 60)


def _write(im, x_frac, y_frac, lines, colour=255):
    im = im.convert("L").copy()
    draw = ImageDraw.Draw(im)
    font = _font(max(10, int(im.height * 0.045)))
    y = int(im.height * y_frac)
    for line in lines:
        draw.text((int(im.width * x_frac), y), line, fill=colour, font=font)
        y += int(im.height * 0.055)
    return im.convert("RGB")


def text_outside_lungs(im, rng):
    """Handwritten note in the bottom band and the top-right corner."""
    return _write(_write(im, 0.04, 0.84, NOTE[:2]), 0.70, 0.02, NOTE[2:])


def text_over_lung(im, rng):
    """The same note written across the upper zone of the lung on the image's right."""
    return _write(im, 0.56, 0.26, NOTE)


def lead_marker(im, rng):
    im = im.convert("L").copy()
    s = int(im.height * 0.07)
    x, y = int(im.width * 0.05), int(im.height * 0.06)
    draw = ImageDraw.Draw(im)
    draw.rectangle([x, y, x + s, y + s], fill=245)
    draw.text((x + s * 0.2, y + s * 0.02), "R", fill=20, font=ImageFont.load_default(int(s * 0.9)))
    return im.convert("RGB")


def dark_border_label(im, rng):
    """A black frame (8% each side) with a typed label in it, as from a film scanner."""
    w, h = im.size
    p = int(max(w, h) * 0.08)
    out = Image.new("L", (w + 2 * p, h + 2 * p), 8)
    out.paste(im.convert("L"), (p, p))
    draw = ImageDraw.Draw(out)
    draw.text((p, h + p + p * 0.2), "Reg 4471/19  12-03-2019", fill=230,
              font=ImageFont.load_default(int(p * 0.45)))
    return out.convert("RGB")


def photographed_film(im, rng):
    """A film photographed on a lightbox with a phone: slight perspective, uneven
    lighting with a glare spot, blur, sensor noise, dark surround, 256 px JPEG."""
    a = np.asarray(_shrink(im, 768).convert("L"), np.float32) / 255
    h, w = a.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    gx, gy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.15, 0.5) * h
    glare = np.exp(-(((xx - gx) / (0.18 * w)) ** 2 + ((yy - gy) / (0.18 * h)) ** 2))
    a = np.clip(0.06 + 0.85 * a * (1 - 0.3 * r2) + 0.22 * glare, 0, 1) ** 1.15
    j = 0.05
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + np.float32(rng.uniform(-j, j, (4, 2)) * [w, h]) + np.float32([[j * w, j * h], [-j * w, j * h],
                                                                               [-j * w, -j * h], [j * w, -j * h]])
    a = cv2.warpPerspective(a, cv2.getPerspectiveTransform(src, dst), (w, h),
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0.04)
    a = cv2.GaussianBlur(a, (0, 0), 1.6)
    a = np.clip(a + rng.normal(0, 0.02, a.shape).astype(np.float32), 0, 1)
    return _jpeg(_shrink(Image.fromarray((a * 255).astype(np.uint8)), 256), 70)


PERTURBATIONS = {
    "clean": lambda im, rng: im.convert("RGB"),
    "downsampled to 256 px": low_res,
    "JPEG q60, full size": jpeg_full_size,
    "256 px + JPEG q60": low_res_jpeg,
    "handwriting outside lungs": text_outside_lungs,
    "handwriting over a lung": text_over_lung,
    "lead marker": lead_marker,
    "dark border + label": dark_border_label,
    "photographed film": photographed_film,
}


def model_input(pil, seg_model, seg_config, device, fmt: FilmFormat = FilmFormat()) -> torch.Tensor:
    return build_transforms(train=False, seg_model=seg_model, seg_config=seg_config, device=device, fmt=fmt)(pil)


def films(manifest: str, n_per_class: int) -> pd.DataFrame:
    m = pd.read_csv(manifest)
    t = m[(m.split == "test") & (m.source == "tbx11k")]
    return pd.concat([g.sample(min(len(g), n_per_class), random_state=0) for _, g in t.groupby("label")]) \
        .reset_index(drop=True)


def mean_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def summarise(scores: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    rows = []
    for model, g in scores.groupby("model"):
        wide = g.pivot(index=["filepath", "label"], columns="perturbation", values="logit").reset_index()
        y = wide.label.to_numpy()
        clean = wide["clean"].to_numpy()
        gap = clean[y == 1].mean() - clean[y == 0].mean()
        thr = thresholds[model]
        for p in PERTURBATIONS:
            if p == "clean":
                continue
            x = wide[p].to_numpy()
            d = x - clean
            dn, dn_lo, dn_hi = mean_ci(d[y == 0] / gap)
            dt, dt_lo, dt_hi = mean_ci(d[y == 1] / gap)
            neg_clean_unflagged = (y == 0) & (clean < thr)
            pos_clean_flagged = (y == 1) & (clean >= thr)
            own_cut = np.quantile(x[y == 1], 0.1, method="lower")
            rows.append({
                "model": model, "perturbation": p,
                "shift_non_tb": dn, "shift_non_tb_lo": dn_lo, "shift_non_tb_hi": dn_hi,
                "shift_tb": dt, "shift_tb_lo": dt_lo, "shift_tb_hi": dt_hi,
                "non_tb_newly_flagged": (x[neg_clean_unflagged] >= thr).mean(),
                "tb_newly_missed": (x[pos_clean_flagged] < thr).mean(),
                "non_tb_flagged": (x[y == 0] >= thr).mean(), "tb_flagged": (x[y == 1] >= thr).mean(),
                "non_tb_flagged_at_90": (x[y == 0] >= own_cut).mean(),
                "auc_clean": roc_auc_score(y, clean),
                "auc_all_altered": roc_auc_score(y, x),
                "auc_only_tb_altered": roc_auc_score(y, np.where(y == 1, x, clean)),
                "auc_only_non_tb_altered": roc_auc_score(y, np.where(y == 0, x, clean)),
                "clean_gap_logit": gap,
            })
    return pd.DataFrame(rows)


BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2 (dataviz default palette)


def figure(example: dict, summary: pd.DataFrame, path: Path):
    """summary: of two models, the older one first."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(PERTURBATIONS)
    fig = plt.figure(figsize=(16, 7.4))
    top, bottom = fig.subfigures(2, 1, height_ratios=[0.42, 1.7], hspace=0.0)
    for ax, p in zip(top.subplots(1, len(names)), names):
        ax.imshow(example[p], cmap="gray")
        ax.set_title(textwrap.fill(p, 18), fontsize=8.5)
        ax.axis("off")

    alts = [p for p in names if p != "clean"][::-1]
    old, new = summary.model.unique()
    axes = bottom.subplots(1, 2, sharex=True, sharey=True)
    for ax, (col, label) in zip(axes, [("shift_non_tb", "Non-TB films"), ("shift_tb", "TB films")]):
        for model, colour in [(new, BLUE), (old, ORANGE)]:
            s = summary[summary.model == model].set_index("perturbation").loc[alts]
            yy = np.arange(len(alts)) + (0.15 if model == new else -0.15)
            ax.hlines(yy, s[f"{col}_lo"] * 100, s[f"{col}_hi"] * 100, color=colour, lw=2)
            ax.plot(s[col] * 100, yy, "o", ms=8, color=colour, mec="white", mew=2, label=model)
        ax.axvline(0, color="#888", lw=1)
        ax.set_yticks(range(len(alts)))
        ax.set_yticklabels(alts, fontsize=9)
        ax.set_xlabel("Change in TB score, % of the clean TB vs non-TB gap", fontsize=9)
        ax.set_title(label, fontsize=10, loc="left")
        ax.grid(axis="x", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    bottom.text(0.01, 0.0, "Dots: mean; lines: 95% bootstrap CI. Positive = more TB-like. "
                "100% would turn a typical non-TB film into a typical TB film.", fontsize=8.5)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_v2.csv")
    ap.add_argument("--out-dir", default="outputs/research")
    ap.add_argument("--models", nargs=2, default=["v1", "v2"], choices=MODELS, help="the older one first")
    ap.add_argument("--per-class", type=int, default=99)
    ap.add_argument("--quick", action="store_true", help="12 films per class")
    ap.add_argument("--replot", action="store_true", help="redraw the figure from the saved summary")
    args = ap.parse_args()
    out = Path(args.out_dir)
    name = "shortcut_stress" if args.models == ["v1", "v2"] else "shortcut_stress_" + "_".join(args.models)
    if args.replot:
        f = films(args.manifest, args.per_class).query("label == 1").iloc[0]
        orig = Image.open(f.filepath).convert("RGB")
        rng = np.random.default_rng(0)
        example = {p: np.asarray(fn(orig, rng).convert("L")) for p, fn in PERTURBATIONS.items()}
        figure(example, pd.read_csv(out / f"{name}_summary.csv"), out / f"{name}.png")
        return

    device = torch.device("cpu")
    seg_model, seg_config = load_segmentation_model(device)
    models = {k: load_classifier(Path("models"), *MODELS[k], device) for k in args.models}
    thresholds = {k: float(np.log(c["triage_threshold"] / (1 - c["triage_threshold"]))) for k, (_, c) in models.items()}
    formats = {k: film_format(c["architecture"]) for k, (_, c) in models.items()}
    df = films(args.manifest, 12 if args.quick else args.per_class)

    rows, example = [], None
    for i, f in df.iterrows():
        rng = np.random.default_rng(i)
        orig = Image.open(f.filepath).convert("RGB")
        altered = {p: fn(orig, rng) for p, fn in PERTURBATIONS.items()}
        batches = {fmt: torch.stack([model_input(im, seg_model, seg_config, device, fmt) for im in altered.values()])
                   for fmt in set(formats.values())}
        with torch.no_grad():
            for k, (model, _) in models.items():
                logits = model(batches[formats[k]])
                rows += [{"filepath": f.filepath, "label": f.label, "subgroup": f.subgroup, "model": k,
                          "perturbation": p, "logit": float(l)} for p, l in zip(altered, (logits[:, 1] - logits[:, 0]).numpy())]
        if example is None and f.label == 1:
            example = {p: np.asarray(im.convert("L")) for p, im in altered.items()}
        if i % 20 == 0:
            print(f"{i + 1}/{len(df)}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(out / f"{name}_scores.csv", index=False)
    summary = summarise(scores, thresholds)
    summary.to_csv(out / f"{name}_summary.csv", index=False)
    figure(example, summary, out / f"{name}.png")
    cols = ["model", "perturbation", "shift_non_tb", "shift_tb", "non_tb_newly_flagged", "tb_newly_missed",
            "non_tb_flagged", "tb_flagged", "non_tb_flagged_at_90", "auc_clean", "auc_all_altered", "auc_only_tb_altered", "auc_only_non_tb_altered"]
    with pd.option_context("display.width", 250):
        print(summary[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
