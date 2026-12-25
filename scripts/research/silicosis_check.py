"""
Check: does the TB model mistake silicosis for TB?

Silicosis and TB look alike on X-ray, and many South African (ex-)miners have one or
both. Every film of data/processed/silicosis_films.csv that is on disk goes through the
app's own reader, lung crop and model. Reports the share flagged as TB in each group
(the groups are explained in scripts/download_silicosis_data.py). The sources reuse some
of each other's films, so each picture is counted once.

    python scripts/download_silicosis_data.py
    python scripts/research/silicosis_check.py
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import binomtest

from src.dataset import even_contrast, film_format
from src.image_io import load_film
from src.infer import analyze_image, load_model_and_config
from src.lung_crop import load_segmentation_model
from src.ood import load_stats

FILMS = Path("data/raw/silicosis")
SAME_PICTURE = 0.97  # correlation of lung-crop thumbnails, as in scripts/check_split_overlap.py
GROUPS = ["silicosis", "silicosis_pattern", "silicosis_plus_other", "other_dust_disease", "other_findings",
          "borderline", "clear", "tb_possible", "tb_silica_exposed", "silicosis_and_tb"]


def start_worker() -> None:
    global app
    torch.set_num_threads(2)
    device = torch.device("cpu")
    model, config = load_model_and_config(device)
    app = (model, config, device, *load_segmentation_model(device), load_stats())


def score(file: str) -> tuple[float, bool, np.ndarray]:
    """TB probability, whether the app would warn that the film is unfamiliar, and a
    thumbnail of the lung crop for finding repeats, with its contrast evened out: without
    that, films of different people look alike."""
    path = FILMS / file
    result = analyze_image(load_film(path.read_bytes(), path.name).image, *app)
    crop = result["model_input"]
    crop = crop if film_format(app[1]["architecture"]).clahe else even_contrast(crop)
    thumb = np.asarray(Image.fromarray(crop).resize((64, 64), Image.BILINEAR), np.float32).ravel()
    thumb -= thumb.mean()
    return result["tb_probability"], bool(result.get("unfamiliar")), thumb / (np.linalg.norm(thumb) + 1e-6)


def first_copies(thumbs: np.ndarray) -> np.ndarray:
    """For each film, the position of the first film showing the same picture (its own if there is none)."""
    return (thumbs @ thumbs.T >= SAME_PICTURE).argmax(axis=1)


def flag_rate(films: pd.DataFrame) -> dict:
    n, k = len(films), int(films.flagged.sum())
    low, high = binomtest(k, n).proportion_ci(method="wilson")
    return {"films": n, "flagged_as_tb": k, "share": k / n, "ci95_low": low, "ci95_high": high}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--films", default="data/processed/silicosis_films.csv")
    ap.add_argument("--out", default="outputs/research/silicosis_check.csv")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    films = pd.read_csv(args.films, keep_default_na=False)
    films = films[[(FILMS / f).exists() for f in films.file]].reset_index(drop=True)
    with ProcessPoolExecutor(args.workers, initializer=start_worker) as pool:
        films["tb_probability"], films["unfamiliar"], thumbs = zip(*pool.map(score, films.file))
    threshold = load_model_and_config(torch.device("cpu"))[1]["triage_threshold"]
    films["flagged"] = films.tb_probability >= threshold
    films["same_as"] = [films.file[j] if j != i else "" for i, j in enumerate(first_copies(np.stack(thumbs)))]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    films[["source", "file", "group", "finding", "tb_probability", "flagged", "unfamiliar", "same_as"]].to_csv(
        args.out, index=False)

    once = films[films.same_as == ""]
    print(f"{len(films)} films, {len(once)} different pictures; flagged as TB at {threshold:.3f} or above\n")
    print(pd.DataFrame([{"group": g, **flag_rate(d)} for g in GROUPS if len(d := once[once.group == g])])
          .round(2).to_string(index=False))
    pooled = {"silicosis, no known TB": once[once.group.isin(["silicosis", "silicosis_pattern"])],
              "clear": once[once.group == "clear"]}
    print("\nBy source:")
    print(pd.DataFrame([{"films_of": name, "source": s, **flag_rate(d)}
                        for name, part in pooled.items() for s, d in [("all", part), *part.groupby("source")] if len(d)])
          .round(2).to_string(index=False))


if __name__ == "__main__":
    main()
