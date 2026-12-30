"""
Turns an uploaded file (PNG, JPEG or DICOM) into an 8-bit grayscale film plus
whatever study metadata it carries.

DICOM is what scanners and PACS actually export, so a usable triage tool has
to take it directly instead of asking staff to screenshot films. Handling:
modality and VOI LUTs (the windowing the scanner intended), MONOCHROME1
inversion (bone dark), and a percentile stretch to 8 bits. Patient name is
deliberately not read; the worklist identifies films by patient ID and
accession number only.

Films come from outside, so a file is opened as one of these three types or not
at all, and only if its picture is no larger than MAX_PIXELS.
"""
import io
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageOps

MAX_PIXELS = 80_000_000  # the largest film in our data sets has 21 million
DEFLATED = b"1.2.840.10008.1.2.1.99"  # marks a DICOM file that is zipped inside, and so can unpack to any size
FRONTAL_VIEWS = {"PA", "AP", "PA/AP", ""}
CHEST_MODALITIES = {"CR", "DX", "DR", ""}


class UnreadableImage(ValueError):
    pass


@dataclass
class LoadedFilm:
    image: Image.Image  # "L" for DICOM/16-bit; PNG/JPEG keep RGB so the colour quality check can run
    source_format: str  # "dicom" | "png" | "jpeg" | "mpo" (a JPEG with extra pictures)
    metadata: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


def is_dicom(raw: bytes, filename: str = "") -> bool:
    return (len(raw) > 132 and raw[128:132] == b"DICM") or filename.lower().endswith((".dcm", ".dicom"))


def _check_size(width: int, height: int) -> None:
    """A file of a few kilobytes can hold a picture that fills the memory."""
    if width * height > MAX_PIXELS:
        raise UnreadableImage(f"Too large for a chest film ({width} x {height} pixels)")


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((arr - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def _tag(ds, name: str) -> str:
    value = getattr(ds, name, "")
    return str(value).strip() if value is not None else ""


def load_dicom(raw: bytes) -> LoadedFilm:
    try:
        import pydicom
        from pydicom.pixels import apply_modality_lut, apply_voi_lut
    except ImportError as e:  # pragma: no cover - dependency is in requirements
        raise UnreadableImage("DICOM support needs the pydicom package") from e

    if DEFLATED in raw:
        raise UnreadableImage("Deflated DICOM files are not supported; export the film uncompressed or as PNG.")
    try:
        ds = pydicom.dcmread(io.BytesIO(raw), force=True)
        _check_size(ds.Columns, ds.Rows)
        ds.pixel_array_options(index=0)  # only the first frame of a multi-frame file
        arr = ds.pixel_array
    except UnreadableImage:
        raise
    except Exception as e:
        raise UnreadableImage(
            f"Could not decode DICOM pixel data ({e.__class__.__name__}). Compressed transfer "
            "syntaxes need pylibjpeg; or export the film as PNG.") from e

    if arr.ndim == 3:  # colour DICOM (secondary capture)
        arr = arr[..., :3].mean(axis=-1)
    arr = apply_modality_lut(arr, ds)
    try:
        arr = apply_voi_lut(arr, ds, index=0)
    except Exception:
        pass
    img = _to_uint8(np.asarray(arr))
    if _tag(ds, "PhotometricInterpretation") == "MONOCHROME1":
        img = 255 - img

    meta = {
        "patient_id": _tag(ds, "PatientID") or None,
        "accession": _tag(ds, "AccessionNumber") or None,
        "study_date": _tag(ds, "StudyDate") or None,
        "modality": _tag(ds, "Modality") or None,
        "view_position": _tag(ds, "ViewPosition") or None,
        "body_part": _tag(ds, "BodyPartExamined") or None,
        "patient_sex": _tag(ds, "PatientSex") or None,
        "patient_age": _tag(ds, "PatientAge") or None,
    }
    warnings = []
    if (meta["modality"] or "").upper() not in CHEST_MODALITIES:
        warnings.append(f"DICOM modality is {meta['modality']}; the model expects a radiograph (CR/DX).")
    if meta["body_part"] and "CHEST" not in meta["body_part"].upper():
        warnings.append(f"DICOM body part is {meta['body_part']}, not CHEST.")
    if (meta["view_position"] or "").upper() not in FRONTAL_VIEWS:
        warnings.append(f"View position is {meta['view_position']}; the model was trained on frontal (PA/AP) films.")
    return LoadedFilm(Image.fromarray(img, mode="L"), "dicom", meta, warnings)


def _upright(pil: Image.Image) -> Image.Image:
    """A phone may store its picture lying on its side, with a note (EXIF) on how to turn it."""
    try:
        return ImageOps.exif_transpose(pil)
    except Exception:  # a damaged note does not make the picture unreadable
        return pil


def load_picture(raw: bytes) -> LoadedFilm:
    pil = Image.open(io.BytesIO(raw), formats=("PNG", "JPEG"))
    _check_size(*pil.size)
    pil.load()
    fmt = (pil.format or "image").lower()
    pil = _upright(pil)
    if pil.mode in ("I;16", "I;16B", "I", "F"):  # 16-bit PNG exports from some viewers
        image = Image.fromarray(_to_uint8(np.asarray(pil)), mode="L")
    else:
        image = pil.convert("RGB")  # keep colour for the quality check; converted to L later
    return LoadedFilm(image, fmt, {}, [])


def load_film(raw: bytes, filename: str = "") -> LoadedFilm:
    """Decode any supported upload. Raises UnreadableImage for anything else."""
    try:
        return load_dicom(raw) if is_dicom(raw, filename) else load_picture(raw)
    except UnreadableImage:
        raise
    except Exception as e:  # a damaged or hostile file can fail anywhere in a decoder
        raise UnreadableImage("Not a readable PNG, JPEG or DICOM file") from e
