import csv
import re
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import DigitalXRayImageStorageForPresentation, ExplicitVRLittleEndian, generate_uid

from scripts import download_silicosis_data
from scripts.download_silicosis_data import CATALOGUE, find_figure, strip_identifiers
from src.image_io import load_film


def _film(path: Path) -> None:
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = DigitalXRayImageStorageForPresentation
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.file_meta.SourceApplicationEntityTitle = "SECRETWARD"
    ds.PatientName, ds.PatientID, ds.PatientBirthDate = "SECRETNAME^X", "SECRET123", "19500101"
    ds.InstitutionName, ds.PatientComments = "SECRET HOSPITAL", "SECRETNAME phoned"
    ds.private_block(0x0099, "SECRETVENDOR", create=True).add_new(1, "LO", "SECRETNAME")
    ds.Modality, ds.PhotometricInterpretation, ds.SamplesPerPixel = "DX", "MONOCHROME1", 1
    ds.Rows, ds.Columns, ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 64, 48, 16, 12, 11, 0
    ds.WindowCenter, ds.WindowWidth = 2000, 3000
    ds.PixelData = np.random.default_rng(0).integers(0, 4096, (64, 48), dtype=np.uint16).tobytes()
    ds.save_as(path, enforce_file_format=True)


def test_strip_identifiers_removes_identity_and_keeps_the_picture(tmp_path):
    path = tmp_path / "film.dcm"
    _film(path)
    before = np.asarray(load_film(path.read_bytes(), path.name).image)
    assert b"SECRET" in path.read_bytes()

    strip_identifiers(path)

    assert b"SECRET" not in path.read_bytes() and b"19500101" not in path.read_bytes()
    assert np.array_equal(before, np.asarray(load_film(path.read_bytes(), path.name).image))
    assert pydicom.dcmread(path).PatientIdentityRemoved == "YES"
    assert [p.name for p in tmp_path.iterdir()] == ["film.dcm"]


def _rows() -> list[dict]:
    with open(CATALOGUE, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_catalogue_files_are_unique_and_credited():
    rows = _rows()
    assert len({r["file"] for r in rows}) == len(rows)
    assert all(r["licence"] and r["credit"] for r in rows)
    by_hand = [r for r in rows if not r["url"]]
    assert {(r["source"], Path(r["file"]).suffix) for r in by_hand} == {("nioh", ".dcm")}
    assert all(r["url"].startswith("https://") for r in rows if r not in by_hand)


def test_a_film_without_a_link_is_left_alone_until_someone_puts_it_there(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(download_silicosis_data, "ROOT", tmp_path)
    monkeypatch.setattr(download_silicosis_data, "catalogue", lambda source: [
        {"file": f"{source}/here.dcm", "url": ""}, {"file": f"{source}/missing.dcm", "url": ""}])
    monkeypatch.setattr(download_silicosis_data, "fetch", lambda *a: (_ for _ in ()).throw(AssertionError("no download")))
    (tmp_path / "nioh").mkdir()
    _film(tmp_path / "nioh" / "here.dcm")

    download_silicosis_data.get_nioh()

    assert b"SECRET" not in (tmp_path / "nioh" / "here.dcm").read_bytes()
    assert "missing.dcm: not downloaded" in capsys.readouterr().out


def test_every_film_has_a_documented_group_and_a_valid_crop():
    for r in _rows():
        assert re.search(rf"\b{r['group']}\b", download_silicosis_data.__doc__), r["file"]
        if r["crop"]:
            left, top, right, bottom = map(int, r["crop"].split())
            assert 0 <= left < right <= 100 and 0 <= top < bottom <= 100, r["file"]


def test_find_figure_takes_the_newest_version_and_only_an_exact_name():
    def listing(*files):
        return "".join(f"<Contents><Key>{k}</Key><ETag>x</ETag><Size>{n}</Size></Contents>" for k, n in files)

    files = [("PMC7.2/gr1.jpg", 900), ("PMC7.10/gr1.jpg", 500), ("PMC7.10/gr1.gif", 90),
             ("PMC7.10/gr10.jpg", 999), ("PMC7.10/gr1.xml", 999)]
    assert find_figure(listing(*files), "gr1") == "PMC7.10/gr1.jpg"
    assert find_figure(listing(*files), "gr2") is None
    assert find_figure("<ListBucketResult></ListBucketResult>", "gr1") is None
