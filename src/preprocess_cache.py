"""
Disk cache of preprocessed classifier inputs.

`src.dataset._preprocess` (lung-field segmentation crop -> border crop -> CLAHE)
dominates CPU training time: the U-Net runs on every image, every epoch, and
several sources ship multi-megapixel PNGs. Its output does not depend on the
epoch, so it is computed once here and stored as a 224x224 grayscale PNG.

Training and evaluation read the cached file and apply only the resize-free
remainder of the transform, so a cached image goes through exactly the same
steps the app applies to an uploaded film (preprocess -> resize to 224).

Usage:
    python -m src.preprocess_cache --manifest data/processed/manifest_v2.csv \
        --manifest data/processed/montgomery_eval_manifest.csv
"""
import argparse
import hashlib
import multiprocessing as mp
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.dataset import IMG_SIZE, _preprocess

CACHE_DIR = Path("data/cache/lungcrop_clahe_224")

_worker_state: dict = {}


def cache_path(filepath, cache_dir=CACHE_DIR) -> Path:
    """Stable per-image cache filename (hash of the normalised absolute source path)."""
    key = str(Path(filepath).resolve()).replace("\\", "/").lower()
    return Path(cache_dir) / f"{hashlib.sha1(key.encode()).hexdigest()[:24]}.png"


def preprocess_to_array(pil_image: Image.Image, seg_model=None, seg_config=None, device=None) -> Image.Image:
    """The cached representation: preprocessed, resized to the network input, single channel."""
    out = _preprocess(pil_image.convert("RGB"), seg_model=seg_model, seg_config=seg_config, device=device)
    return out.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR).convert("L")


def _init_worker(use_lung_crop: bool, seg_ckpt_dir):
    import torch

    torch.set_num_threads(1)
    if use_lung_crop:
        from src.lung_crop import load_segmentation_model

        model, config = load_segmentation_model(device=torch.device("cpu"), ckpt_dir=seg_ckpt_dir)
        _worker_state.update(seg_model=model, seg_config=config)


def _process_one(job):
    src, dst = job
    try:
        with Image.open(src) as im:
            out = preprocess_to_array(im, _worker_state.get("seg_model"), _worker_state.get("seg_config"))
        tmp = Path(dst).with_suffix(".tmp.png")
        out.save(tmp)
        tmp.replace(dst)
        return None
    except Exception as e:  # report and keep going; a bad file should not kill a 15k-image pass
        return f"{src}: {e}"


def build_cache(filepaths, cache_dir=CACHE_DIR, workers: int = 6, use_lung_crop: bool = True,
                seg_ckpt_dir=None) -> dict:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(str(p), str(cache_path(p, cache_dir))) for p in dict.fromkeys(filepaths)]
    todo = [j for j in jobs if not Path(j[1]).exists()]
    errors = []
    if todo:
        if workers <= 1:
            _init_worker(use_lung_crop, seg_ckpt_dir)
            results = map(_process_one, todo)
            errors = [r for r in tqdm(results, total=len(todo), desc="preprocess") if r]
        else:
            with mp.get_context("spawn").Pool(workers, _init_worker, (use_lung_crop, seg_ckpt_dir)) as pool:
                results = pool.imap_unordered(_process_one, todo, chunksize=8)
                errors = [r for r in tqdm(results, total=len(todo), desc="preprocess") if r]
    return {"total": len(jobs), "built": len(todo) - len(errors), "errors": errors}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", action="append", required=True)
    parser.add_argument("--cache-dir", default=str(CACHE_DIR))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    paths = []
    for m in args.manifest:
        paths += pd.read_csv(m)["filepath"].tolist()
    report = build_cache(paths, args.cache_dir, workers=args.workers)
    print(f"{report['total']} images, {report['built']} newly cached, {len(report['errors'])} errors")
    for e in report["errors"][:20]:
        print("  ", e)


if __name__ == "__main__":
    main()
