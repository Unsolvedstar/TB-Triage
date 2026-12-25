"""
Scores a saved classifier (best_model.pt + config.json) on the multi-source
internal test split and on every external site, with the same report format
as training (src/evaluation.py), so old and new models are compared on
identical films.

Also writes every film's TB probability (<out stem>_probs.csv) so models can
be compared or ensembled afterwards without re-running them
(scripts/compare_models.py).

Usage:
    python scripts/evaluate_model.py --ckpt-dir models --out outputs/eval_v1.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.dataset import FilmFormat, TBChestXrayDataset, film_format
from src.eval_cross_source import load_classifier
from src.evaluation import auc_within_sources, score_report, summary_line
from src.preprocess_cache import cache_dir_for
from src.train import EXTERNAL_SETS, evaluate


def score_sets(model, device, manifest, cache_dir, fmt: FilmFormat) -> pd.DataFrame:
    """One row per film: set, source, subgroup, filepath, label, prob."""
    sets = [("internal_test", manifest)] + [(k, v) for k, v in EXTERNAL_SETS.items() if Path(v).exists()]
    frames = []
    for name, path in sets:
        ds = TBChestXrayDataset(path, split="test", device=device, cache_dir=cache_dir, fmt=fmt)
        labels, probs = evaluate(model, DataLoader(ds, batch_size=64, num_workers=2), device)
        df = ds.df.reset_index(drop=True)
        frames.append(pd.DataFrame({
            "set": name,
            "source": df["source"] if "source" in df else name,
            "subgroup": df["subgroup"] if "subgroup" in df else df["label"].map({0: "normal", 1: "tb"}),
            "filepath": df["filepath"],
            "label": labels,
            "prob": probs,
        }))
    return pd.concat(frames, ignore_index=True)


def reports_from_probs(scores: pd.DataFrame, threshold: float, n_boot: int) -> dict:
    report = {}
    for name, g in scores.groupby("set", sort=False):
        groups = (g["source"] + "/" + g["subgroup"]).to_numpy() if name == "internal_test" else None
        report[name] = score_report(g["label"].to_numpy(), g["prob"].to_numpy(), threshold, n_boot, subgroups=groups)
        if name == "internal_test":
            report[name]["auc_within_source"] = auc_within_sources(g["label"], g["prob"], g["source"], n_boot)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="models")
    ap.add_argument("--best-model-name", default="best_model.pt")
    ap.add_argument("--config-name", default="config.json")
    ap.add_argument("--manifest", default="data/processed/manifest_v2.csv")
    ap.add_argument("--cache-dir", help="default: the folder for the model's architecture")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    device = torch.device("cpu")
    model, config = load_classifier(Path(args.ckpt_dir), args.best_model_name, args.config_name, device)
    arch = config["architecture"]
    scores = score_sets(model, device, args.manifest, args.cache_dir or cache_dir_for(arch), film_format(arch))
    report = reports_from_probs(scores, config["triage_threshold"], args.n_boot)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    scores.to_csv(out.with_name(out.stem + "_probs.csv"), index=False)
    for name, r in report.items():
        print(summary_line(name, r))
    for src, r in report["internal_test"]["auc_within_source"].items():
        print(f"  within {src:16s} n={r['n']:4d} TB={r['n_tb']:3d}  AUC {r['auc']:.3f} "
              f"({r['auc_ci95'][0]:.3f}-{r['auc_ci95'][1]:.3f})")


if __name__ == "__main__":
    main()
