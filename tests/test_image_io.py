import io

import numpy as np
import pytest
from PIL import Image

from src.image_io import UnreadableImage, is_dicom, load_film


def make_dicom_bytes(photometric="MONOCHROME2", modality="DX", view="PA", body_part="CHEST") -> bytes:
    """A small, valid, uncompressed 16-bit DICOM film with a bright left half."""
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset("film.dcm", {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.PatientID, ds.PatientName, ds.AccessionNumber = "PID-0042", "Doe^Jane", "ACC-7"
    ds.StudyDate, ds.Modality, ds.ViewPosition, ds.BodyPartExamined = "20261221", modality, view, body_part
    ds.PatientSex, ds.PatientAge = "F", "034Y"
    arr = np.zeros((64, 64), dtype=np.uint16)
    arr[:, :32] = 3000
    arr[:, 32:] = 200
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, photometric
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.PixelData = arr.tobytes()
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


def test_png_round_trip_keeps_rgb_for_quality_check():
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), (10, 20, 30)).save(buf, format="PNG")
    film = load_film(buf.getvalue(), "x.png")
    assert film.source_format == "png" and film.image.size == (40, 30) and film.metadata == {}


def test_sixteen_bit_png_is_scaled_to_eight_bit():
    arr = (np.arange(64 * 64, dtype=np.uint16).reshape(64, 64) * 16)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    film = load_film(buf.getvalue(), "deep.png")
    out = np.asarray(film.image)
    assert film.image.mode == "L" and out.min() == 0 and out.max() == 255


def test_dicom_metadata_and_no_patient_name():
    film = load_film(make_dicom_bytes(), "a.dcm")
    assert film.source_format == "dicom"
    assert film.metadata["patient_id"] == "PID-0042" and film.metadata["view_position"] == "PA"
    assert "Doe" not in str(film.metadata)
    assert film.warnings == []
    arr = np.asarray(film.image)
    assert arr[:, :32].mean() > arr[:, 32:].mean()


def test_dicom_monochrome1_is_inverted():
    arr = np.asarray(load_film(make_dicom_bytes(photometric="MONOCHROME1"), "a.dcm").image)
    assert arr[:, :32].mean() < arr[:, 32:].mean()


def test_dicom_wrong_view_and_body_part_warn():
    film = load_film(make_dicom_bytes(view="LL", body_part="KNEE", modality="CT"), "a.dcm")
    text = " ".join(film.warnings)
    assert "frontal" in text and "KNEE" in text and "CT" in text


def test_detection_and_garbage():
    assert is_dicom(make_dicom_bytes())
    assert is_dicom(b"", "scan.DCM")
    with pytest.raises(UnreadableImage):
        load_film(b"definitely not an image", "x.png")


def _altered(change) -> bytes:
    """make_dicom_bytes() after change(ds)."""
    pydicom = pytest.importorskip("pydicom")
    ds = pydicom.dcmread(io.BytesIO(make_dicom_bytes()))
    change(ds)
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


def test_pictures_too_large_for_a_film_are_refused_before_they_are_unpacked():
    buf = io.BytesIO()
    Image.new("1", (10_000, 9_000)).save(buf, format="PNG")
    with pytest.raises(UnreadableImage, match="Too large"):
        load_film(buf.getvalue(), "x.png")
    with pytest.raises(UnreadableImage, match="Too large"):
        load_film(_altered(lambda ds: ds.update({"Rows": 60_000, "Columns": 60_000})), "x.dcm")


def test_deflated_dicom_is_refused():
    def deflate(ds):
        ds.file_meta.TransferSyntaxUID = "1.2.840.10008.1.2.1.99"

    with pytest.raises(UnreadableImage, match="Deflated"):
        load_film(_altered(deflate), "x.dcm")


@pytest.mark.parametrize("fmt", ["GIF", "BMP", "TIFF", "WEBP", "JPEG2000"])
def test_other_image_formats_are_refused(fmt):
    buf = io.BytesIO()
    Image.new("RGB", (40, 30)).save(buf, format=fmt)
    with pytest.raises(UnreadableImage):
        load_film(buf.getvalue(), "x.png")


def test_damaged_dicom_is_refused_not_a_crash():
    from pydicom.dataset import Dataset

    with pytest.raises(UnreadableImage):
        load_film(_altered(lambda ds: setattr(ds, "ModalityLUTSequence", [Dataset()])), "x.dcm")


def test_only_the_first_frame_of_a_multi_frame_dicom_is_read():
    def add_frame(ds):
        ds.NumberOfFrames = 2
        ds.PixelData += bytes(reversed(ds.PixelData))  # bright on the other side

    assert np.array_equal(np.asarray(load_film(_altered(add_frame), "x.dcm").image), np.asarray(load_film(make_dicom_bytes(), "x.dcm").image))


def _jpeg_on_its_side(note: bytes | None = None) -> bytes:
    """A picture with a white left half, stored turned a quarter to the left as a phone does, with the note to turn it back."""
    upright = Image.new("L", (120, 200), 0)
    upright.paste(255, (0, 0, 60, 200))
    exif = Image.Exif()
    exif[274] = 6
    buf = io.BytesIO()
    upright.rotate(90, expand=True).save(buf, format="JPEG", exif=exif if note is None else note)
    return buf.getvalue()


def test_phone_picture_on_its_side_is_turned_upright():
    film = load_film(_jpeg_on_its_side(), "photo.jpg")
    assert film.source_format == "jpeg"
    assert film.image.size == (120, 200)
    pixels = np.asarray(film.image.convert("L"))
    assert pixels[:, :50].mean() > 200 and pixels[:, 70:].mean() < 50


def test_damaged_turning_note_does_not_make_a_picture_unreadable():
    film = load_film(_jpeg_on_its_side(b"Exif\x00\x00MM\x00*\xff\xff\xff\xff\x00"), "photo.jpg")
    assert film.image.size == (200, 120)
