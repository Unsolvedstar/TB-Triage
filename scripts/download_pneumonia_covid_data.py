"""
Downloads the open COVID-19 and pneumonia chest X-ray sets (no account needed)
and writes one pointer file per set.

  covidchest  github.com/ieee8023/covid-chestxray-dataset: 268 frontal X-rays
           (~120 MB) collected from publications, nearly all of confirmed COVID-19.
           Many are full-size, so they can test the TB model. metadata.csv gives
           each film's licence; many have none stated, so use them for testing
           only. Its films from Radiopaedia and Eurorad (half of the set, and most
           of its other pneumonias) are left out: those sites do not allow AI use.
           covidqu and covid19 contain small copies of many of these films.
  rsna_sample  900 random films of the rsna set below (~350 MB), for testing: 300
           with lung opacity (pneumonia), 300 with other abnormalities, 300 normal.
  rsna_train   4,500 films of the rsna set (~1.8 GB), for training: 1,500 of each
           class, half PA and half AP, one film per person and class and view, and
           nobody who is in rsna_sample.
  rsna     iamtapendu/rsna-pneumonia-processed-dataset (~12 GB, PNG + metadata CSV)
           RSNA Pneumonia Detection Challenge films: lung opacity, normal, and
           "no lung opacity / not normal". All classes come from the same
           hospital (NIH), so this is the main pneumonia source. RSNA's terms
           allow commercial and non-commercial use. They forbid trying to identify
           patients, and ask for credit to NIH and RSNA when the films are shared
           (rsna.org, "Pneumonia Detection Challenge Terms of Use and Attribution").
  covid_ar TCIA collection COVID-19-AR (~3.0 GB, DICOM, CC BY 4.0,
           doi.org/10.7937/tcia.2020.py71-5978): 250 full-size frontal films of
           104 patients with confirmed COVID-19 in Arkansas, USA. Mostly bedside (AP)
           films. This is the COVID set to test the TB model on.
  covidqu  anasmohammedtahir/covidqu (COVID-QU-Ex, ~1.2 GB, CC BY-SA 4.0)
           COVID-19, non-COVID pneumonia and normal films, with lung masks. All
           are 256x256, and the TB model over-calls TB below 512 px (MIN_SIDE_PX
           in src/quality.py), so do not measure TB false alarms on them.
  covid19  tawsifurrahman/covid19-radiography-database (~0.8 GB)
           Earlier release from the same team. Largely overlaps covidqu; kept
           for its metadata sheets, which name each film's original source.

Caution: in covidqu and covid19 the classes come from different hospitals, and
some pneumonia films are of small children, so a model can score well by
recognising the source or the age instead of the disease. They also re-package
RSNA films. Remove duplicates and check by source before training or testing.

Usage:
    python scripts/download_pneumonia_covid_data.py [covidchest] [rsna_sample] [rsna_train] [covid_ar] [rsna] [covidqu] [covid19]
"""
import argparse
import csv
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.download_silicosis_data import fetch

HANDLES = {
    "rsna": "iamtapendu/rsna-pneumonia-processed-dataset",
    "covidqu": "anasmohammedtahir/covidqu",
    "covid19": "tawsifurrahman/covid19-radiography-database",
}
RAW_DIR = Path("data/raw")
COVIDCHEST = "https://raw.githubusercontent.com/ieee8023/covid-chestxray-dataset/master/"
RSNA_FILES = f"https://www.kaggle.com/api/v1/datasets/download/{HANDLES['rsna']}/"
RSNA_CLASSES = ("Lung Opacity", "No Lung Opacity / Not Normal", "Normal")
RSNA_PEOPLE = "https://s3.amazonaws.com/east1.public.rsna.org/AI/2018/pneumonia-challenge-dataset-mappings_2018.json"
IDC_SQL = "https://api.imaging.datacommons.cancer.gov/v3/sql"


def get_covidchest() -> Path:
    root = RAW_DIR / "covidchest"
    with open(fetch(f"{COVIDCHEST}metadata.csv", root / "metadata.csv"), encoding="utf-8", newline="") as f:
        films = [r for r in csv.DictReader(f)
                 if r["modality"] == "X-ray" and r["view"] in ("PA", "AP") and r["folder"] == "images"
                 and not re.search("radiopaedia|eurorad", r["url"] + r["clinical_notes"] + r["other_notes"], re.I)]
    seen = set()  # one film of every patient first, so that an unfinished download is already useful
    films.sort(key=lambda r: r["patientid"] in seen or seen.add(r["patientid"]) or False)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda r: fetch(f"{COVIDCHEST}images/{quote(r['filename'])}", root / r["filename"]), films))
    return root.resolve()


def rsna_table() -> list[dict]:
    """One row per RSNA film. RSNA's "patientId" is one per film; "person" is the NIH patient it shows."""
    root, name = RAW_DIR / "rsna_sample", "stage2_train_metadata.csv"
    with open(fetch(RSNA_FILES + name, root / name), encoding="utf-8", newline="") as f:
        films = {r["patientId"]: r for r in csv.DictReader(f)}
    for r in json.loads(fetch(RSNA_PEOPLE, root / Path(RSNA_PEOPLE).name).read_text()):
        if r["subset_img_id"] in films:
            films[r["subset_img_id"]]["person"] = r["img_id"].split("_")[0]
    return sorted(films.values(), key=lambda r: r["patientId"])


def rsna_test_films(films: list[dict], per_class: int = 300) -> list[dict]:
    return [r for c in RSNA_CLASSES for r in random.Random(0).sample([r for r in films if r["class"] == c], per_class)]


def rsna_train_films(films: list[dict], per_class_and_view: int = 750) -> list[dict]:
    tested = {r["person"] for r in rsna_test_films(films)}
    films = [r for r in films if r["person"] not in tested and int(r["age"]) >= 15]
    random.Random(1).shuffle(films)
    groups = [list({r["person"]: r for r in films if r["class"] == c and r["position"] == view}.values())[:per_class_and_view]
              for c in RSNA_CLASSES for view in ("PA", "AP")]
    return [r for one_of_each in zip(*groups) for r in one_of_each]  # an unfinished download is balanced too


def fetch_rsna(films: list[dict], root: Path) -> Path:
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda r: fetch(f"{RSNA_FILES}Training%2FImages%2F{r['patientId']}.png", root / f"{r['patientId']}.png"),
                      films))
    return root.resolve()


def get_rsna_sample() -> Path:
    return fetch_rsna(rsna_test_films(rsna_table()), RAW_DIR / "rsna_sample")


def get_rsna_train() -> Path:
    return fetch_rsna(rsna_train_films(rsna_table()), RAW_DIR / "rsna_train")


def get_covid_ar(limit: int | None = None) -> Path:
    """Fetch the frontal chest X-rays of the COVID-19-AR collection. They come from the copy on the
    US National Cancer Institute's Imaging Data Commons: TCIA's own server drops slow connections
    and cannot resume them."""
    root = RAW_DIR / "covid_ar"
    query = ("SELECT PatientID, SeriesInstanceUID, aws_bucket, crdc_series_uuid FROM index "
             "WHERE collection_id = 'covid_19_ar' AND Modality IN ('CR', 'DX') "
             "AND coalesce(SeriesDescription, '') NOT ILIKE '%lateral%' AND StudyDescription NOT ILIKE '%abdominal%' "
             # one film of every patient first, so that an unfinished download is already useful
             "ORDER BY ROW_NUMBER() OVER (PARTITION BY PatientID ORDER BY SeriesInstanceUID), PatientID")
    request = Request(IDC_SQL, json.dumps({"sql": query}).encode(), {"Content-Type": "application/json"})
    films = json.load(urlopen(request, timeout=60))["rows"]

    def one(series: dict) -> None:  # every X-ray series here holds one film
        film = root / f"{series['PatientID']}_{series['SeriesInstanceUID'].rsplit('.', 1)[-1]}.dcm"
        if film.exists():
            return
        bucket = f"https://{series['aws_bucket']}.s3.amazonaws.com/"
        listing = urlopen(f"{bucket}?list-type=2&prefix={series['crdc_series_uuid']}/", timeout=60).read().decode()
        fetch(bucket + re.search(r"<Key>([^<]+\.dcm)</Key>", listing)[1], film)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one, films[:limit]))
    return root.resolve()


SINGLE_FILMS = {"covidchest": get_covidchest, "rsna_sample": get_rsna_sample, "rsna_train": get_rsna_train,
                "covid_ar": get_covid_ar}


def main():
    import kagglehub

    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="*", help=f"any of {', '.join([*SINGLE_FILMS, *HANDLES])} (default: all)")
    names = ap.parse_args().sets or [*SINGLE_FILMS, *HANDLES]
    unknown = set(names) - {*SINGLE_FILMS, *HANDLES}
    if unknown:
        ap.error(f"unknown set(s): {', '.join(sorted(unknown))}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in names:
        root = SINGLE_FILMS[name]() if name in SINGLE_FILMS else kagglehub.dataset_download(HANDLES[name])
        pointer = RAW_DIR / f"{name}_dataset_path.json"
        pointer.write_text(json.dumps({"dataset_root": str(root)}, indent=2))
        print(f"{name} cached at {root}; wrote pointer file: {pointer}", flush=True)


if __name__ == "__main__":
    main()
