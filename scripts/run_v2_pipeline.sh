#!/usr/bin/env bash
# v2 model pipeline, as it was actually run (December 2026):
#   manifest -> lung-crop cache -> leakage check -> CXR linear probe -> partial fine-tune
#   -> every candidate and the live model scored on the same films -> comparison table.
# Pick the candidate with the highest validation AUC (from v2.1 on: within 0.005 of the
# best counts as a tie, broken by AUC on 256-px stress films; README "Model", item 4),
# then deploy it with scripts/deploy_model.py and refit the OOD detector (see README, "v2").
# Each step's log goes to logs/; about 2.5 hours on an 8-core laptop CPU, most of it the cache.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs outputs/eval
CACHE=data/cache/lungcrop_clahe_224
M=data/processed/manifest_v2.csv
EXT="--manifest data/processed/montgomery_eval_manifest.csv --manifest data/processed/pakistan_eval_manifest.csv"

echo "[1/7] manifest without exclusions $(date +%T)"
python scripts/build_training_manifest.py --exclude-overlap none > logs/manifest_v2.log 2>&1

echo "[2/7] preprocessing cache $(date +%T)"
python -m src.preprocess_cache --manifest $M $EXT --workers 6 > logs/cache_v2.log 2>&1

echo "[3/7] leakage check, then drop val/test copies of training films $(date +%T)"
python scripts/check_split_overlap.py --manifest $M > logs/split_overlap.log 2>&1
python scripts/build_training_manifest.py >> logs/manifest_v2.log 2>&1

echo "[4/7] CXR linear probe $(date +%T)"
python scripts/linear_probe.py --arch densenet121_cxr --manifest $M --cache-dir $CACHE \
  --out models/candidates/cxr_probe > logs/probe_cxr.log 2>&1

echo "[5/7] fine-tune last dense block from the probe $(date +%T)"
python -m src.train --arch densenet121_cxr --manifest $M --cache-dir $CACHE \
  --init-from models/candidates/cxr_probe/best_model.pt --freeze-until denseblock4 \
  --epochs 4 --batch-size 32 --lr 1e-4 --weight-decay 1e-4 --cosine --num-workers 3 \
  --eval-external --ckpt-dir models/candidates/cxr_ft --out-dir outputs/cxr_ft > logs/train_cxr_ft.log 2>&1

echo "[6/7] score candidates and the live model on the same films $(date +%T)"
python scripts/evaluate_model.py --ckpt-dir models --out outputs/eval/live.json > logs/eval_live.log 2>&1
python scripts/evaluate_model.py --ckpt-dir models/candidates/cxr_probe --out outputs/eval/cxr_probe.json > logs/eval_probe.log 2>&1
python scripts/evaluate_model.py --ckpt-dir models/candidates/cxr_ft --out outputs/eval/cxr_ft.json > logs/eval_ft.log 2>&1

echo "[7/7] comparison $(date +%T)"
python scripts/compare_models.py outputs/eval/live_probs.csv outputs/eval/cxr_probe_probs.csv \
  outputs/eval/cxr_ft_probs.csv --out outputs/eval/comparison.csv | tee logs/compare.log
grep -E "best checkpoint|val AUC" logs/probe_cxr.log logs/train_cxr_ft.log | tail -8
echo "done $(date +%T)"
