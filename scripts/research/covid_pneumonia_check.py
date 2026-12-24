"""
Check: does the TB model mistake COVID-19 and pneumonia for TB?

Sends films of patients with COVID-19, pneumonia or another abnormality through the app's
own reader, lung crop and model, and reports the share flagged as TB. It counts one film
per patient and each picture once, and leaves out children under 15 (where the age is
known) and films below 512 px, on which the model over-calls TB (MIN_SIDE_PX in
src/quality.py). For comparison, v2.1 flags 17% of the normal RSNA films in the internal
test split (outputs/eval/cxr_probe_lowres_probs.csv).

    python scripts/download_pneumonia_covid_data.py covidchest rsna_sample covid_ar
    python scripts/research/covid_pneumonia_check.py
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from PIL import Image

from silicosis_check import first_copies, flag_rate, score, start_worker
from src.infer import load_model_and_config
from src.quality import MIN_SIDE_PX

RAW = Path("data/raw")
GROUPS = {"Pneumonia/Viral/COVID-19": "covid", "Lung Opacity": "pneumonia",
          "No Lung Opacity / Not Normal": "other abnormality"}


def read_table(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def list_films(raw: Path) -> pd.DataFrame:
    """The films on disk that belong to one of GROUPS, first film of each patient only."""
    rsna = read_table(raw / "rsna_sample/stage2_train_metadata.csv")
    # RSNA's "patientId" is one per film; the NIH file name starts with the real patient number
    links = raw / "rsna_sample/pneumonia-challenge-dataset-mappings_2018.json"
    person = {r["subset_img_id"]: r["img_id"].split("_")[0] for r in json.loads(links.read_text())} if rsna else {}
    rows = [("covidchest", GROUPS.get(r["finding"]), r["view"], r["patientid"], raw / "covidchest" / r["filename"])
            for r in read_table(raw / "covidchest/metadata.csv")]
    rows += [("rsna", GROUPS.get(r["class"]), r["position"], person[r["patientId"]], raw / "rsna_sample" / f"{r['patientId']}.png")
             for r in rsna if int(r["age"]) >= 15]
    rows += [("covid_ar", "covid", "", p.stem.split("_")[0], p) for p in sorted((raw / "covid_ar").glob("*.dcm"))]
    films = pd.DataFrame(rows, columns=["source", "group", "view", "patient", "file"])
    films = films[films.group.notna() & films.file.map(Path.exists)]
    large = films.file.map(lambda p: p.suffix == ".dcm" or min(Image.open(p).size) >= MIN_SIDE_PX)
    return films[large].drop_duplicates(["source", "patient"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/research/covid_pneumonia_check.csv")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    films = list_films(RAW)
    with ProcessPoolExecutor(args.workers, initializer=start_worker) as pool:
        results = pool.map(score, [str(p.resolve()) for p in films.file], chunksize=4)
        films["tb_probability"], films["unfamiliar"], thumbs = zip(*results)
    threshold = load_model_and_config(torch.device("cpu"))[1]["triage_threshold"]
    films["flagged"] = films.tb_probability >= threshold
    films["file"] = films.file.map(Path.as_posix)
    films["same_as"] = [films.file[j] if j != i else "" for i, j in enumerate(first_copies(np.stack(thumbs)))]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    films.to_csv(args.out, index=False)

    once = films[films.same_as == ""]
    print(f"{len(films)} patients, {len(once)} different pictures; flagged as TB at {threshold:.3f} or above\n")
    for keys in (["group", "source"], ["group", "source", "view"]):
        print(pd.DataFrame([{**dict(zip(keys, k)), **flag_rate(d), "unfamiliar": d.unfamiliar.mean()}
                            for k, d in once.groupby(keys)]).round(2).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
