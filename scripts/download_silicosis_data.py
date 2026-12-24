"""
Downloads the freely available silicosis / pneumoconiosis chest films. No
account or signed agreement is needed for any of these. Interrupted downloads
resume when the script is run again.

  nioh   South Africa's National Institute for Occupational Health teaching
         repository on silicotuberculosis: 10 films of silica-exposed people
         (8 DICOM, 2 JPEG), with the readers' conclusion in each filename.
         Only the JPEG films are downloaded: ask the NIOH for the DICOM films
         and put them in data/raw/silicosis/nioh/.
         Terms: non-commercial use, adaptation allowed, acknowledge "Reduction
         of Silicosis in the Non-mining Sector, Department of Employment and
         Labour".
  ilo    ILO 2022-D standard films for the International Classification of
         Radiographs of Pneumoconioses (DICOM, ~360 MB). Free to download, but
         (c) ILO 2022: ask the ILO before redistributing them.
  niosh  NIOSH B Reader study syllabus: 133 films (DICOM, ~1.4 GB) with the
         reference ILO readings, from NIOSH's public download server.

  japan  Japan's Ministry of Health, Labour and Welfare: 38 cases from the draft
         revision of its pneumoconiosis standard films (JPEG), with shadow type,
         category and dust exposure. Public Data Licence 1.0, attribution.
  journals  Chest films from open-access case reports on silicosis, from PubMed
         Central's open-data copy. Creative Commons; the licence and credit of
         each one are in the catalogue. Only single frontal films of at least
         512 px on the short side are listed, because the TB model over-calls TB
         on smaller films (MIN_SIDE_PX in src/quality.py). Some carry arrows.

The catalogue, data/processed/silicosis_films.csv, lists every film with its
reading, licence and one of these groups:

  silicosis             silicosis named by the source, or rounded or large shadows
                        in someone who worked with silica (Japan)
  silicosis_pattern     the same shadows, but the source names no disease or dust;
                        coal dust can look the same
  silicosis_plus_other  silicosis and another disease that also shows on the film
  silicosis_and_tb      both
  tb_silica_exposed     TB in a silica-exposed person, silicosis absent or doubtful
  tb_possible           the readers recorded that TB may be present
  other_dust_disease    irregular shadows, or a dust other than silica
  other_findings, borderline, clear

A TB alarm on silicosis_and_tb, tb_silica_exposed or tb_possible is not a mistake.

These are teaching, reference and case-report films, picked because the findings
are clear or unusual, and there are few of them. They suit a safety test (does
the TB model flag silicosis as TB?) and a trial detector (README, experiment 8),
not a detector for the app or an estimate of real-world accuracy.

Deliberately not included: Silicodata (Akhter et al. 2025). It needs a licence
agreement signed by an institution, and the copies on Kaggle break that licence.

Usage:
    python scripts/download_silicosis_data.py [nioh] [ilo] [niosh] [japan] [journals]
"""
import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.download_pakistan_data import safe_extract

ROOT = Path("data/raw/silicosis")
DOWNLOADS = Path("data/raw/silicosis_dl")
POINTER_PATH = Path("data/raw/silicosis_dataset_path.json")

CATALOGUE = Path("data/processed/silicosis_films.csv")
PMC_OPEN_DATA = "https://pmc-oa-opendata.s3.amazonaws.com/"
FIGURE_TYPES = (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".gif")
ILO_ZIP = "https://www.ilo.org/legacy/english/labadmin-osh/ilo-radiographs-dicoms.zip"
NIOSH_BASE = "https://ftp.cdc.gov/pub/NIOSH-SYLLABUS/"
NIOSH_ZIP = "Syllabus-DICOM.zip"
NIOSH_KEYS = "Syllabus-AnswerKeys-20241025.pdf"  # readings of films 20 to 83

DISPLAY_TAGS = [
    "Modality", "BodyPartExamined", "ViewPosition", "PhotometricInterpretation", "SamplesPerPixel",
    "PlanarConfiguration", "Rows", "Columns", "BitsAllocated", "BitsStored", "HighBit", "PixelRepresentation",
    "PixelSpacing", "ImagerPixelSpacing", "PixelAspectRatio", "WindowCenter", "WindowWidth", "VOILUTFunction",
    "VOILUTSequence", "RescaleIntercept", "RescaleSlope", "RescaleType", "ModalityLUTSequence",
    "PresentationLUTShape", "LossyImageCompression", "PixelData",
]


def fetch(url: str, dest: Path, attempts: int = 30) -> Path:
    """Download url to dest with curl (ships with Windows 10+, macOS and most Linux), resuming
    from dest's .part file after a dropped connection."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    command = ["curl", "-fL", "--no-progress-meter", "-C", "-", "--connect-timeout", "30",
               "--speed-limit", "1000", "--speed-time", "180", "-o", str(part), url]
    for attempt in range(1, attempts + 1):
        code = subprocess.run(command).returncode
        if code == 0:
            part.replace(dest)
            print(f"  {dest.name}: {dest.stat().st_size / 1e6:.1f} MB", flush=True)
            return dest
        if code == 33:  # this server cannot resume, so start the file again
            part.unlink(missing_ok=True)
        if code == 22:  # the server answered with an HTTP error, so retrying will not help
            break
        print(f"  {dest.name}: connection dropped (curl {code}), attempt {attempt}; resuming", flush=True)
        time.sleep(min(5 * attempt, 60))
    raise RuntimeError(f"Could not download {url}. Run the script again to resume.")


def strip_identifiers(path: Path) -> None:
    """Rewrite a DICOM file with only what is needed to display the film.

    Tags are kept from a short list, not removed from a list, so an identifier in an
    unexpected or private tag is dropped as well."""
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import generate_uid

    film = pydicom.dcmread(path)
    if film.get("PatientIdentityRemoved") == "YES":
        return
    clean = Dataset()
    for keyword in DISPLAY_TAGS:
        if keyword in film:
            clean[keyword] = film[keyword]
    clean.PatientIdentityRemoved = "YES"
    clean.DeidentificationMethod = "All tags dropped except those needed for display"
    clean.SOPClassUID = film.SOPClassUID
    clean.SOPInstanceUID = generate_uid()
    clean.file_meta = FileMetaDataset()
    clean.file_meta.TransferSyntaxUID = film.file_meta.TransferSyntaxUID
    clean.file_meta.MediaStorageSOPClassUID = clean.SOPClassUID
    clean.file_meta.MediaStorageSOPInstanceUID = clean.SOPInstanceUID
    temporary = path.with_name(path.name + ".tmp")
    clean.save_as(temporary, enforce_file_format=True)
    temporary.replace(path)


def catalogue(source: str) -> list[dict]:
    with open(CATALOGUE, encoding="utf-8", newline="") as f:
        return [row for row in csv.DictReader(f) if row["source"] == source]


def get_nioh() -> None:
    for row in catalogue("nioh"):
        path = ROOT / row["file"]
        if row["url"]:
            fetch(row["url"], path)
        if not path.exists():
            print(f"  {path.name}: not downloaded, ask the NIOH for it", flush=True)
        elif path.suffix == ".dcm":
            strip_identifiers(path)


def get_japan() -> None:
    for row in catalogue("japan"):
        fetch(row["url"], ROOT / row["file"])


def find_figure(listing: str, stem: str) -> str | None:
    """The key of an article's figure in a PMC open-data listing: newest version of the article, largest file."""
    found = [(int(key.split("/")[0].rsplit(".", 1)[1]), int(size), key)
             for key, size in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", listing)
             if Path(key).stem == stem and Path(key).suffix.lower() in FIGURE_TYPES]
    return max(found)[2] if found else None


def get_journals() -> None:
    from PIL import Image

    def one(row: dict) -> str | None:
        dest = ROOT / row["file"]
        if dest.exists():
            return None
        pmcid, stem = dest.stem.split("_", 1)
        cache = DOWNLOADS / "journals"
        try:
            listing = fetch(f"{PMC_OPEN_DATA}?list-type=2&prefix={pmcid}.", cache / f"{dest.stem}.xml")
            key = find_figure(listing.read_text(encoding="utf-8"), stem)
            if key is None:
                return f"{row['file']}: figure not in the article's files"
            figure = fetch(PMC_OPEN_DATA + key, cache / key.replace("/", "_"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            if figure.suffix.lower() in (".jpg", ".jpeg") and not row["crop"]:
                shutil.copyfile(figure, dest)
            else:
                image = Image.open(figure).convert("RGB")
                if row["crop"]:  # left, top, right and bottom, in per cent of the figure
                    image = image.crop([int(v) * side // 100 for v, side in zip(row["crop"].split(), image.size * 2)])
                image.save(dest, quality=95)
        except (RuntimeError, OSError) as e:
            return f"{row['file']}: {e}"
        return None

    with ThreadPoolExecutor(6) as pool:
        problems = [p for p in pool.map(one, catalogue("journals")) if p]
    for p in problems:
        print(f"  MISSING {p}", flush=True)


def get_ilo() -> None:
    safe_extract(fetch(ILO_ZIP, DOWNLOADS / "ilo-radiographs-dicoms.zip"), ROOT / "ilo")


def unzip_deflate64(archive: Path, dest: Path) -> None:
    """Unpack a zip compressed with Deflate64, as NIOSH's is. Python's zipfile cannot read it, and
    Windows' own tar.exe writes files of the right size with the wrong contents, so use Info-ZIP's
    unzip, which checks every file. It comes with macOS, most Linux and Git for Windows."""
    with zipfile.ZipFile(archive) as z:
        unsafe = [n for n in z.namelist() if Path(n).name != n or "\\" in n]
    if unsafe:
        raise ValueError(f"Unexpected folders in {archive.name}: {unsafe[:3]}")
    git = shutil.which("git")
    beside_git = [d / "usr/bin/unzip.exe" for d in Path(git).resolve().parents] if git else []
    tool = shutil.which("unzip") or next((str(t) for t in beside_git if t.exists()), None)
    if tool is None:
        raise RuntimeError(f"Unpacking {archive.name} needs the unzip program (it comes with Git for Windows).")
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run([tool, "-q", "-o", str(archive), "-d", str(dest)], check=True)


def get_niosh() -> None:
    fetch(NIOSH_BASE + NIOSH_KEYS, ROOT / "niosh" / NIOSH_KEYS)
    unzip_deflate64(fetch(NIOSH_BASE + NIOSH_ZIP, DOWNLOADS / NIOSH_ZIP), ROOT / "niosh")


SETS = {"nioh": get_nioh, "ilo": get_ilo, "niosh": get_niosh, "japan": get_japan, "journals": get_journals}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="*", help=f"any of {', '.join(SETS)} (default: all)")
    names = ap.parse_args().sets or list(SETS)
    unknown = set(names) - set(SETS)
    if unknown:
        ap.error(f"unknown set(s): {', '.join(sorted(unknown))}")

    ROOT.mkdir(parents=True, exist_ok=True)
    for name in names:
        print(f"{name}:", flush=True)
        SETS[name]()
        n = sum(1 for p in (ROOT / name).rglob("*") if p.is_file())
        print(f"{name}: {n} files under {ROOT / name}", flush=True)
    POINTER_PATH.write_text(json.dumps({"dataset_root": str(ROOT.resolve())}, indent=2))
    print(f"Wrote pointer file: {POINTER_PATH}")


if __name__ == "__main__":
    main()
