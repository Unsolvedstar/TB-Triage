"""
Side-by-side comparison of models scored by scripts/evaluate_model.py, on the
same films, from their saved per-film probabilities (<name>_probs.csv).

    python scripts/compare_models.py outputs/eval/v1_probs.csv outputs/eval/cxr_ft_probs.csv \
        --ensemble v1+cxr_ft

Columns: pooled AUC on the internal test split, AUC within each mixed-class
source (scanner shared by both classes, so the cleaner disease measure), and
AUC on each external site, all with 95% bootstrap CIs. --ensemble a+b adds the
mean of the two models' logits as another row.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.eval_cross_source import bootstrap_ci

EPS = 1e-6


def load(path: str) -> tuple[str, pd.DataFrame]:
    name = Path(path).stem.removesuffix("_probs")
    return name, pd.read_csv(path)


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def ensemble(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    keys = ["set", "filepath"]
    m = a.merge(b[keys + ["prob"]], on=keys, suffixes=("_a", "_b"), validate="one_to_one")
    if len(m) != len(a):
        raise ValueError("The two models were scored on different films")
    m["prob"] = 1 / (1 + np.exp(-(logit(m["prob_a"]) + logit(m["prob_b"])) / 2))
    return m.drop(columns=["prob_a", "prob_b"])


def auc_cell(labels, probs, n_boot) -> str:
    labels, probs = np.asarray(labels), np.asarray(probs)
    if labels.min() == labels.max():
        return "—"
    lo, hi = bootstrap_ci(labels, probs, roc_auc_score, n_boot=n_boot)
    return f"{roc_auc_score(labels, probs):.3f} ({lo:.3f}-{hi:.3f})"


def row(df: pd.DataFrame, n_boot: int) -> dict:
    out = {}
    internal = df[df["set"] == "internal_test"]
    out["internal (pooled)"] = auc_cell(internal["label"], internal["prob"], n_boot)
    for src, g in internal.groupby("source"):
        if g["label"].nunique() == 2:
            out[f"within {src}"] = auc_cell(g["label"], g["prob"], n_boot)
    for name, g in df[df["set"] != "internal_test"].groupby("set"):
        out[name] = auc_cell(g["label"], g["prob"], n_boot)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probs", nargs="+", help="*_probs.csv files from scripts/evaluate_model.py")
    ap.add_argument("--ensemble", action="append", default=[], help="name_a+name_b: add their logit-mean ensemble")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", help="also write the table as CSV")
    args = ap.parse_args()

    models = dict(load(p) for p in args.probs)
    for spec in args.ensemble:
        a, b = spec.split("+")
        models[spec] = ensemble(models[a], models[b])

    table = pd.DataFrame({name: row(df, args.n_boot) for name, df in models.items()}).T
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.to_string())
    if args.out:
        table.to_csv(args.out)


if __name__ == "__main__":
    main()
