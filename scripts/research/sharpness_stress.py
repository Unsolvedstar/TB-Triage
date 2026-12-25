"""
Experiment: does the TB score rise when only the film's sharpness changes?

In TBX11K and Shenzhen the TB films are the sharper ones (sharpness_by_class.py),
the mirror image of the Kaggle blur confound, and among New Delhi "DB" normals
v2.1's score tracks sharpness (README, research 6; dadb_machine_check.py shows
that is not why DB is over-flagged). Here clean TBX11K *validation* films are
altered in ways that have nothing to do with the patient and scored through the
full app pipeline:

  * sharpened            unsharp mask, sigma 2 px at 512, amount 1.0
                         (inside the range of the --sharp-copies training copies)
  * strongly sharpened   amount 2.0 (beyond that range)
  * processed look       multi-frequency processing (src/film_transforms.py),
                         never trained on: checks the fix generalises
  * 256 px               shrunk, so resolution robustness is checked on the
                         same films

Validation films, not the test split or DA/DB, because this decides between
candidates (README "Model", item 4). Every densenet121_cxr probe shares the
frozen backbone, so features are computed once per film and version, and each
candidate's folded head is applied to them; its validation AUC comes from the
cached features of the whole validation split. v1 (its own backbone) runs in full.
v3 reads the altered films from files, through the feature store of
scripts/rad_dino_probe.py; lung_changes_check.py uses the same files.

    python scripts/research/sharpness_stress.py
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

from scripts.rad_dino_probe import stored_films, tb_log_odds
from shortcut_stress import model_input
from src.eval_cross_source import load_classifier
from src.film_transforms import processed_look, shrink, unsharp
from src.lung_crop import load_segmentation_model
from src.ood import extract_features

VERSIONS = {
    "clean": lambda im: im,
    "sharpened": lambda im: unsharp(im, 2.0, 1.0),
    "strongly sharpened": lambda im: unsharp(im, 2.0, 2.0),
    "processed look": processed_look,
    "256 px": lambda im: shrink(im, 256).convert("RGB"),
}
SHARPENING = ["sharpened", "strongly sharpened", "processed look"]
# Frozen-backbone probes, scored from shared features. Candidate folders, not models/best_model.pt,
# so the rows stay the same models whatever is deployed.
PROBES = {
    "v2": "models/candidates/cxr_probe",
    "v2.1": "models/candidates/cxr_probe_lowres",
    "sharp + 256 px copies": "models/candidates/cxr_probe_sharp",
    "same, prevalence-matched": "models/candidates/cxr_probe_sharp_pm",
}
V1 = ("models", "best_model_augmented_shenzhen.pt", "config_augmented_shenzhen.json")
V3 = ("models/candidates/rad_dino", "best_model.pt", "config.json")
FEATURES = Path("data/cache/features/densenet121_cxr.npz")
ALTERED = Path("data/cache/altered")


def stress_films(manifest: str, n_non_tb: int) -> pd.DataFrame:
    m = pd.read_csv(manifest)
    v = m[(m.split == "val") & (m.source == "tbx11k")]
    return pd.concat([v[v.label == 1], v[v.label == 0].sample(min(n_non_tb, (v.label == 0).sum()), random_state=0)]) \
        .reset_index(drop=True)


def save_versions(df: pd.DataFrame) -> pd.DataFrame:
    """Every version of every film as a file. Returns df once per version, with the columns version and file."""
    ALTERED.mkdir(parents=True, exist_ok=True)
    out = []
    for i, (name, alter) in enumerate(VERSIONS.items()):
        files = df.filepath.tolist() if name == "clean" else [str(ALTERED / f"{Path(p).stem}_{i}.png") for p in df.filepath]
        for film, file in zip(df.filepath, files):
            if not Path(file).exists():
                alter(Image.open(film).convert("RGB")).convert("L").save(file)
        out.append(df.assign(version=name, file=files))
    return pd.concat(out, ignore_index=True)


def compute(df: pd.DataFrame, cache: Path) -> dict:
    """{version: cxr-backbone features (N, 1024)} and {version: v1 logits (N,)}, cached in `cache`."""
    if cache.exists():
        with np.load(cache) as z:
            if list(z["filepaths"]) == df.filepath.tolist():
                return {k: z[k] for k in z.files if k != "filepaths"}
    device = torch.device("cpu")
    seg_model, seg_config = load_segmentation_model(device)
    cxr, _ = load_classifier(Path(PROBES["v2.1"]), "best_model.pt", "config.json", device)
    v1, _ = load_classifier(Path(V1[0]), V1[1], V1[2], device)
    out = {f"{k}|{v}": [] for k in ("feat", "v1") for v in VERSIONS}
    for i, f in df.iterrows():
        orig = Image.open(f.filepath).convert("RGB")
        x = torch.stack([model_input(fn(orig), seg_model, seg_config, device) for fn in VERSIONS.values()])
        with torch.no_grad():
            feats = extract_features(cxr, "densenet121_cxr", x).numpy()
            o = v1(x)
            v1_logit = (o[:, 1] - o[:, 0]).numpy()
        for j, v in enumerate(VERSIONS):
            out[f"feat|{v}"].append(feats[j])
            out[f"v1|{v}"].append(v1_logit[j])
        if i % 50 == 0:
            print(f"{i + 1}/{len(df)}", flush=True)
    out = {k: np.stack(v) for k, v in out.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, filepaths=np.array(df.filepath.tolist()), **out)
    return out


def head(ckpt_dir: str):
    """(logit function on backbone features, threshold logit) of a folded probe checkpoint."""
    model, config = load_classifier(Path(ckpt_dir), "best_model.pt", "config.json", torch.device("cpu"))
    w = (model.classifier.weight[1] - model.classifier.weight[0]).detach().numpy().astype(np.float64)
    b = float((model.classifier.bias[1] - model.classifier.bias[0]).detach())
    t = config["triage_threshold"]
    return (lambda F: F.astype(np.float64) @ w + b), float(np.log(t / (1 - t)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_v2.csv")
    ap.add_argument("--non-tb", type=int, default=400, help="non-TB validation films (all 98 TB films are used)")
    ap.add_argument("--out-dir", default="outputs/research")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    df = stress_films(args.manifest, args.non_tb)
    y = df.label.to_numpy()
    data = compute(df, out_dir / "sharpness_stress_features.npz")

    with np.load(FEATURES, allow_pickle=False) as z:
        store = dict(zip(z["paths"].tolist(), z["feats"]))
    m = pd.read_csv(args.manifest)
    val = m[m.split == "val"]
    Fval = np.stack([store[p] for p in val.filepath])
    # The live pipeline and the preprocessing cache should give the same features for clean films.
    r = np.corrcoef(np.stack([store[p] for p in df.filepath]).ravel(), data["feat|clean"].ravel())[0, 1]
    print(f"live vs cached features, clean stress films: r = {r:.4f}")

    scorers = {}
    for name, d in PROBES.items():
        if (Path(d) / "best_model.pt").exists():
            f, thr = head(d)
            scorers[name] = ({v: f(data[f"feat|{v}"]) for v in VERSIONS}, thr,
                             roc_auc_score(val.label, f(Fval)))
    _, v1_config = load_classifier(Path(V1[0]), V1[1], V1[2], torch.device("cpu"))
    v3, v3_config = load_classifier(Path(V3[0]), V3[1], V3[2], torch.device("cpu"))
    altered = save_versions(df)
    store = stored_films(altered.file)
    v3_score = altered.file.map(dict(zip(store.paths, tb_log_odds(store, v3))))
    logit = lambda config: float(np.log(config["triage_threshold"] / (1 - config["triage_threshold"])))
    scorers = {"v1": ({v: data[f"v1|{v}"] for v in VERSIONS}, logit(v1_config), np.nan), **scorers,
               "v3": ({v: v3_score[altered.version == v].to_numpy() for v in VERSIONS}, logit(v3_config), v3_config["training"]["val_auc"])}

    rows = []
    for name, (s, thr, val_auc) in scorers.items():
        clean = s["clean"]
        gap = clean[y == 1].mean() - clean[y == 0].mean()
        for v in VERSIONS:
            x = s[v]
            rows.append({"model": name, "version": v, "val_auc_all_sources": val_auc,
                         "auc": roc_auc_score(y, x), "non_tb_flagged": (x[y == 0] >= thr).mean(),
                         "tb_flagged": (x[y == 1] >= thr).mean(),
                         "non_tb_shift": ((x - clean)[y == 0] / gap).mean()})
    res = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "sharpness_stress.csv", index=False)
    with pd.option_context("display.width", 200):
        print(res.round(3).to_string(index=False))

    summary = res.pivot(index="model", columns="version", values="auc")
    summary["mean sharpening AUC"] = summary[SHARPENING].mean(1)
    summary.insert(0, "val AUC", res.groupby("model").val_auc_all_sources.first())
    flagged = res.pivot(index="model", columns="version", values="non_tb_flagged")
    summary["non-TB flagged clean"] = flagged["clean"]
    summary["non-TB flagged, mean sharpening"] = flagged[SHARPENING].mean(1)
    summary = summary.loc[list(scorers)]
    summary.to_csv(out_dir / "sharpness_stress_summary.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print("\n" + summary.round(3).to_string())


if __name__ == "__main__":
    main()
