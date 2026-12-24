"""
Puts a trained candidate into service.

  * copies its best_model.pt + config.json into models/ (setting the version label),
  * writes models/model_card.json from scripts/evaluate_model.py's report, so the
    app's Model card page shows the deployed model's measured performance,
  * writes models/previous_model_card.json so the page can compare old and new,
  * keeps the model being replaced as best_model_<tag>.pt + config_<tag>.json
    (skipped when an identical checkpoint is already saved under another name),
  * retires models/ood_stats.npz, which describes the old model's features.

    python scripts/deploy_model.py --candidate models/candidates/cxr_ft \\
        --report outputs/eval/cxr_ft.json --previous-report outputs/eval/v1.json \\
        --version "v2 · CXR DenseNet-121 · Dec 2026" --previous-version "v1 · ImageNet DenseNet-121"

Afterwards: refit the OOD detector (scripts/fit_ood.py), restart the backend, and
use Calibration > Re-score all cases so existing cases carry the new model's scores.

models/lung_changes.json (the second check) stays in place. The app only uses it with
the network it was made for, so it keeps working when just the TB classifier is new.
Its results on the Model card page are for the old model until you run
scripts/research/lung_changes_check.py --save.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def deploy(candidate: Path, report: Path, models_dir: Path = Path("models"), version: str | None = None,
           previous_report: Path | None = None, previous_version: str | None = None,
           previous_tag: str = "previous") -> dict:
    live_ckpt, live_cfg = models_dir / "best_model.pt", models_dir / "config.json"
    evaluation = json.loads(report.read_text())
    actions = []

    previous_label = previous_version
    if live_ckpt.exists():
        old_cfg = json.loads(live_cfg.read_text()) if live_cfg.exists() else {}
        previous_label = previous_label or old_cfg.get("version") or old_cfg.get("architecture", "previous model")
        digest = sha1(live_ckpt)
        kept = [p for p in models_dir.glob("best_model_*.pt") if sha1(p) == digest]
        if kept:
            actions.append(f"previous model already saved as {kept[0].name}")
        else:
            shutil.copy2(live_ckpt, models_dir / f"best_model_{previous_tag}.pt")
            if live_cfg.exists():
                shutil.copy2(live_cfg, models_dir / f"config_{previous_tag}.json")
            actions.append(f"previous model saved as best_model_{previous_tag}.pt")

    config = json.loads((candidate / "config.json").read_text())
    if version:
        config["version"] = version
    internal = evaluation.get("internal_test", {})
    if "auc" in internal:  # describe the deployed model by the report the app will show
        config.update(test_auc=internal["auc"], test_sensitivity_at_threshold=internal["sensitivity"],
                      test_specificity_at_threshold=internal["specificity"])
    shutil.copy2(candidate / "best_model.pt", live_ckpt)
    live_cfg.write_text(json.dumps(config, indent=2))
    (models_dir / "model_card.json").write_text(json.dumps(evaluation, indent=2))
    actions.append(f"deployed {candidate} as {config.get('version', config['architecture'])}")

    if previous_report is not None:
        card = {"version": previous_label or "previous model", "evaluation": json.loads(previous_report.read_text())}
        (models_dir / "previous_model_card.json").write_text(json.dumps(card, indent=2))
        actions.append("wrote previous_model_card.json")

    ood = models_dir / "ood_stats.npz"
    if ood.exists():
        ood.replace(models_dir / f"ood_stats_{previous_tag}.npz")
        actions.append(f"retired ood_stats.npz (fitted to the old model) as ood_stats_{previous_tag}.npz")
    return {"config": config, "actions": actions}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", type=Path, required=True, help="folder with best_model.pt + config.json")
    ap.add_argument("--report", type=Path, required=True, help="scripts/evaluate_model.py output for the candidate")
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--version", help="version label shown in the app")
    ap.add_argument("--previous-report", type=Path, help="evaluate_model.py output for the model being replaced")
    ap.add_argument("--previous-version", help="label for the model being replaced")
    ap.add_argument("--previous-tag", default="previous", help="file suffix for the replaced model's backup")
    args = ap.parse_args()
    out = deploy(args.candidate, args.report, args.models_dir, args.version, args.previous_report,
                 args.previous_version, args.previous_tag)
    for line in out["actions"]:
        print("-", line)
    print("Next: python scripts/fit_ood.py --manifest data/processed/manifest_v2.csv "
          "--cache-dir data/cache/lungcrop_clahe_224, restart the backend, then re-score cases.")


if __name__ == "__main__":
    main()
