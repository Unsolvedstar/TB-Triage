"""
Experiment: how many confirmed local films does a new site need before adapting
the model (not just its threshold) pays off?

For each external site, repeatedly draw k confirmed TB + k confirmed not-TB
"local" films, adapt, and test on the site's remaining films. Methods:

  global      the deployed model as is (default threshold)
  threshold   deployed model, threshold re-tuned on the local films (what the app does today)
  local_only  logistic regression trained on the local films alone
  adapted     deployed score + a correction learned from the local films, penalised towards zero,
              i.e. logit = z_global + w.x + b with an L2 penalty on w (so few films barely move it)

Regularisation strength and every threshold are chosen by cross-validation
inside the local films only; the site's test films never inform a choice.
Uses the cached backbone features (scripts/linear_probe.py), so it runs in
minutes on a CPU.

    python scripts/research/site_adaptation.py
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.train import find_threshold_for_target_sensitivity, sensitivity_at_threshold

SITES = {
    "montgomery": ("data/processed/montgomery_eval_manifest.csv", [5, 10, 20, 30, 40], 100),
    "pakistan": ("data/processed/pakistan_eval_manifest.csv", [5, 10, 20, 50, 100, 200], 30),
}
LAMBDAS = (0.03, 0.3, 3.0, 30.0)
LOCAL_CS = (0.001, 0.01, 0.1)
TARGET_SENS = 0.95


def global_scaler(feats: dict, manifest: str, floor_frac: float = 1.0):
    """The same standardisation the deployed probe was fitted with (median-floored sigma)."""
    df = pd.read_csv(manifest)
    X = np.stack([feats[p] for p in df.loc[df.split == "train", "filepath"]])
    mu, sd = X.mean(0), X.std(0)
    sd = np.maximum(sd, floor_frac * np.median(sd))
    return mu, sd


def fit_offset_logreg(X, z, y, lam):
    """argmin mean logloss(y, z + Xw + b) + lam/2 |w|^2  ->  (w, b)."""
    n, d = X.shape

    def f(theta):
        w, b = theta[:d], theta[d]
        logit = z + X @ w + b
        p = 1 / (1 + np.exp(-logit))
        loss = np.mean(np.logaddexp(0, logit) - y * logit) + 0.5 * lam * w @ w
        r = (p - y) / n
        return loss, np.concatenate([X.T @ r + lam * w, [r.sum()]])

    res = minimize(f, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return res.x[:d], res.x[d]


def _oof(X, z, y, fit, predict, n_splits, seed):
    """Out-of-fold predictions on the local films (for choosing settings and thresholds honestly)."""
    oof = np.zeros(len(y))
    for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
        oof[va] = predict(fit(X[tr], z[tr], y[tr]), X[va], z[va])
    return oof


def adapt(X, z, y, seed):
    """Choose lambda by inner CV AUC; return (fitted params, out-of-fold local scores)."""
    k = min(5, int(y.sum()), int((1 - y).sum()))
    best = None
    for lam in LAMBDAS:
        oof = _oof(X, z, y, lambda a, b, c: fit_offset_logreg(a, b, c, lam),
                   lambda p, a, b: b + a @ p[0] + p[1], k, seed)
        auc = roc_auc_score(y, oof)
        if best is None or auc > best[0]:
            best = (auc, lam, oof)
    return fit_offset_logreg(X, z, y, best[1]), best[2], best[1]


def local_only(X, y, seed):
    k = min(5, int(y.sum()), int((1 - y).sum()))
    best = None
    for C in LOCAL_CS:
        mk = lambda a, _z, c, C=C: LogisticRegression(C=C, max_iter=2000).fit(a, c)  # noqa: E731
        oof = _oof(X, np.zeros(len(y)), y, mk, lambda m, a, _z: m.decision_function(a), k, seed)
        auc = roc_auc_score(y, oof)
        if best is None or auc > best[0]:
            best = (auc, C, oof)
    return LogisticRegression(C=best[1], max_iter=2000).fit(X, y), best[2]


def sens_spec(y, s, thr):
    se, sp = sensitivity_at_threshold(y, s, thr)
    return float(se), float(sp)


def run_site(name, feats, mu, sd, W, b, default_logit_thr, ks, repeats, seed=0):
    path = SITES[name][0]
    df = pd.read_csv(path)
    X = (np.stack([feats[p] for p in df.filepath]) - mu) / sd
    Xraw = np.stack([feats[p] for p in df.filepath])
    logits = Xraw @ W.T + b
    z = logits[:, 1] - logits[:, 0]
    y = df.label.to_numpy().astype(int)
    rng = np.random.default_rng(seed)
    rows = []
    for k in ks:
        for r in range(repeats):
            loc = np.r_[rng.choice(np.flatnonzero(y == 1), k, replace=False),
                        rng.choice(np.flatnonzero(y == 0), k, replace=False)]
            test = np.setdiff1d(np.arange(len(y)), loc)
            yl, yt = y[loc], y[test]
            base = dict(site=name, k_per_class=k, repeat=r, n_test=len(test), n_test_tb=int(yt.sum()))

            auc_g = roc_auc_score(yt, z[test])
            rows.append({**base, "method": "global", "auc": auc_g,
                         **dict(zip(("sens", "spec"), sens_spec(yt, z[test], default_logit_thr)))})

            thr = find_threshold_for_target_sensitivity(yl, z[loc], TARGET_SENS)
            rows.append({**base, "method": "threshold", "auc": auc_g,
                         **dict(zip(("sens", "spec"), sens_spec(yt, z[test], thr)))})

            (w, b0), oof, lam = adapt(X[loc], z[loc], yl, seed + r)
            s = z[test] + X[test] @ w + b0
            thr = find_threshold_for_target_sensitivity(yl, oof, TARGET_SENS)
            rows.append({**base, "method": "adapted", "auc": roc_auc_score(yt, s), "lambda": lam,
                         **dict(zip(("sens", "spec"), sens_spec(yt, s, thr)))})

            model, oof = local_only(X[loc], yl, seed + r)
            s = model.decision_function(X[test])
            thr = find_threshold_for_target_sensitivity(yl, oof, TARGET_SENS)
            rows.append({**base, "method": "local_only", "auc": roc_auc_score(yt, s),
                         **dict(zip(("sens", "spec"), sens_spec(yt, s, thr)))})
        print(f"{name} k={k} done", flush=True)
    return rows


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["site", "k_per_class", "method"])
    out = g.agg(auc_mean=("auc", "mean"), auc_p05=("auc", lambda s: s.quantile(0.05)),
                auc_p95=("auc", lambda s: s.quantile(0.95)), sens_mean=("sens", "mean"),
                spec_mean=("spec", "mean"), n_test=("n_test", "first"), n_test_tb=("n_test_tb", "first"))
    return out.reset_index()


# Printed on the figure so the plot never travels without it.
CAVEATS = {
    "pakistan": "Caution: TB and normal films here come from different\n"
                "sources; the film corners alone separate them (AUC 0.99).\n"
                "This curve shows how fast a site shortcut is learned,\nnot TB detection.",
}


def plot(summary: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"adapted": ("#257de0", "-", "Deployed model + local correction"),
             "local_only": ("#f47230", "-", "Trained on local films only")}
    sites = list(summary.site.unique())
    fig, axes = plt.subplots(1, len(sites), figsize=(5.2 * len(sites), 3.6), squeeze=False)
    for ax, site in zip(axes[0], sites):
        s = summary[summary.site == site]
        g = s[s.method == "global"]
        ax.axhline(g.auc_mean.mean(), color="#7a7a7a", ls="--", lw=1.5, label="Deployed model, no adaptation")
        for m, (c, ls, label) in style.items():
            d = s[s.method == m].sort_values("k_per_class")
            ax.fill_between(d.k_per_class, d.auc_p05, d.auc_p95, color=c, alpha=0.12, lw=0)
            ax.plot(d.k_per_class, d.auc_mean, color=c, ls=ls, lw=2, marker="o", ms=5, label=label)
        ax.set_title(site.capitalize(), fontsize=11, loc="left")
        if site in CAVEATS:
            ax.text(0.98, 0.42, CAVEATS[site], transform=ax.transAxes, ha="right", va="center",
                    fontsize=8.5, color="#444", wrap=True)
        ax.set_xlabel("Confirmed local films per class")
        ax.set_ylabel("AUC on the site's other films")
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0][0].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/cache/features/densenet121_cxr.npz")
    ap.add_argument("--checkpoint", default="models/best_model_v2.pt")  # the README results; models/best_model.pt is v2.1
    ap.add_argument("--config", default="models/config_v2.json")
    ap.add_argument("--manifest", default="data/processed/manifest_v2.csv")
    ap.add_argument("--out-dir", default="outputs/research")
    ap.add_argument("--quick", action="store_true", help="few repeats (smoke test)")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    if cfg["architecture"] != "densenet121_cxr" or cfg.get("training", {}).get("method") != "linear_probe":
        raise SystemExit("Expects the deployed v2 probe (its classifier must act on the cached features).")
    d = np.load(args.features, allow_pickle=False)
    feats = dict(zip([str(p) for p in d["paths"]], d["feats"]))
    sd_ = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    W, b = sd_["classifier.weight"].numpy(), sd_["classifier.bias"].numpy()
    t = cfg["triage_threshold"]
    default_logit_thr = float(np.log(t / (1 - t)))
    mu, sd = global_scaler(feats, args.manifest)

    rows = []
    for name, (_, ks, repeats) in SITES.items():
        rows += run_site(name, feats, mu, sd, W, b, default_logit_thr, ks, 3 if args.quick else repeats)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "site_adaptation_runs.csv", index=False)
    summary = summarise(df)
    summary.to_csv(out / "site_adaptation_summary.csv", index=False)
    plot(summary, out / "site_adaptation.png")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summary.round(3).to_string(index=False))


def replot(out_dir="outputs/research"):
    """Redraws the figure from the saved summary (no re-run)."""
    out = Path(out_dir)
    plot(pd.read_csv(out / "site_adaptation_summary.csv"), out / "site_adaptation.png")


if __name__ == "__main__":
    main()
