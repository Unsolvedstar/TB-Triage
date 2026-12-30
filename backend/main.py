"""
FastAPI backend for the TB screening triage web app.

Wraps the PyTorch pipeline (src/infer.py, src/lung_crop.py) behind an HTTP
API and keeps a persistent reading worklist (src/worklist.py):

  upload -> case queued -> background worker scores it (probability, heatmap
  on the full film, OOD + quality checks, second check for lung changes)
  -> reviewer records outcome

Everything stays on this machine: the SQLite worklist, the per-case images
under data/cases/ and the site settings in data/settings.json.

There is no login. guard() keeps other websites and other computer names out.
See "Security" in the README before serving it to other computers.

Run (from repo root):
    uvicorn backend.main:app --reload --port 8000
"""
import base64
import csv
import io
import json
import logging
import os
import re
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image
from pydantic import BaseModel
from pytorch_grad_cam.utils.image import show_cam_on_image

from src.gradcam import heatmap_rgba
from src.image_io import UnreadableImage, load_film
from src.infer import analyze_image, load_model_and_config
from src.insights import (
    daily_volume, detect_drift, feedback_agreement, forecast_arrivals, review_turnaround, score_histogram,
)
from src.lung_changes import load_check as load_lung_check
from src.lung_crop import load_segmentation_model
from src.ood import load_stats as load_ood_stats
from src.quality import assess_quality, is_borderline
from src.recalibrate import MIN_PER_CLASS, model_threshold, recalibrate_threshold, tb_films_needed
from src.worklist import CaseStore

log = logging.getLogger("triage")

DATA_DIR = Path(os.environ.get("TRIAGE_DATA_DIR", "data"))  # worklist, case images, settings
MODEL_CARD = Path("models/model_card.json")
PREVIOUS_CARD = Path("models/previous_model_card.json")  # {"version", "evaluation"} of the model this one replaced
# Not the Pakistan set: its films are too small (256 px)
DEMO_MANIFEST = Path("data/processed/montgomery_eval_manifest.csv")
DEMO_PER_CLASS = {"1": 5, "0": 7}
DISPLAY_MAX_SIDE = 2048
MAX_UPLOAD_BYTES = 200 * 2**20  # per film; the largest DICOM film in our data sets has 42 MB
WORKER_ENABLED = True  # tests switch this off and call process_pending() directly

_state: dict = {}
_model_lock = threading.Lock()


# ---------------------------------------------------------------------------
# startup / worker
# ---------------------------------------------------------------------------
def _settings_path() -> Path:
    return DATA_DIR / "settings.json"


def _load_settings() -> dict:
    try:
        return json.loads(_settings_path().read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_settings(settings: dict) -> None:
    path = _settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_suffix(".tmp")
    new.write_text(json.dumps(settings, indent=2))
    new.replace(path)  # in one step: half a file would silently bring back the default threshold


def _load_everything() -> None:
    _state["store"] = CaseStore(DATA_DIR / "worklist.db", DATA_DIR / "cases")
    _state["settings"] = _load_settings()
    _state["store"].requeue_interrupted()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model, config = load_model_and_config(device)
    except FileNotFoundError as e:
        _state["error"] = str(e)
        return
    try:
        seg_model, seg_config = load_segmentation_model(device)
    except FileNotFoundError:
        seg_model, seg_config = None, None
    _state.update(model=model, config=config, device=device, seg_model=seg_model, seg_config=seg_config,
                  ood_stats=load_ood_stats(), lung_check=load_lung_check(model))


def _worker_loop(stop: threading.Event, wake: threading.Event) -> None:
    while not stop.is_set():
        try:
            did_work = process_one()
        except Exception:  # never let the worker thread die
            log.exception("worker error")
            did_work = False
        if not did_work:
            wake.wait(1.0)
            wake.clear()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_everything()
    stop, wake = threading.Event(), threading.Event()
    _state["wake"] = wake
    thread = None
    if WORKER_ENABLED and "model" in _state:
        thread = threading.Thread(target=_worker_loop, args=(stop, wake), daemon=True, name="triage-worker")
        thread.start()
    yield
    stop.set()
    wake.set()
    if thread:
        thread.join(timeout=10)


# The built-in /docs pages are off: they run scripts from an outside server next to patient data.
app = FastAPI(title="TB Screening Triage API", lifespan=lifespan, docs_url=None, redoc_url=None)


# ---------------------------------------------------------------------------
# who may use the app
# ---------------------------------------------------------------------------
def _name(address: str) -> str | None:
    """The name in "name:port"."""
    try:
        return urlsplit(f"//{address}").hostname
    except ValueError:
        return None


OWN_NAMES = {"localhost", "127.0.0.1", "::1"}
SITE_NAMES = {_name(a.strip()) for a in os.environ.get("TRIAGE_ALLOWED_HOSTS", "").split(",")} - {None}
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'; object-src 'none'",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Referrer-Policy": "same-origin",
    "X-Content-Type-Options": "nosniff",
}


@app.middleware("http")
async def guard(request: Request, call_next):
    """Without a login, any website open in the same browser could use this app: read films through a
    name of its own that points to this computer, or send a form that changes the TB threshold."""
    host = request.headers.get("host", "")
    sender = request.headers.get("origin", f"//{host}").partition("//")[2]  # browsers add the website that sends a form
    only_reads = request.method in ("GET", "HEAD", "OPTIONS")  # and other websites cannot see the answer
    if _name(host) not in OWN_NAMES | SITE_NAMES:
        response = JSONResponse({"detail": "Open this app as localhost, or add its name to TRIAGE_ALLOWED_HOSTS (see the README)."}, 400)
    elif not only_reads and sender != host and _name(sender) not in SITE_NAMES:
        response = JSONResponse({"detail": "Request from another website refused."}, 403)
    else:
        response = await call_next(request)
    response.headers.update(SECURITY_HEADERS)
    if request.scope["path"].startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"  # patient data: keep it out of the browser's cache on disk
    return response


def _require_model():
    if "model" not in _state:
        raise HTTPException(503, _state.get("error", "Model not loaded"))


def _store() -> CaseStore:
    if "store" not in _state:
        raise HTTPException(503, "Not ready")
    return _state["store"]


def _model_version() -> str:
    config = _state.get("config", {})
    return config.get("version") or config.get("architecture", "unknown")


# ---------------------------------------------------------------------------
# thresholds
# ---------------------------------------------------------------------------
def _target_sensitivity() -> float:
    return float(_state.get("config", {}).get("target_sensitivity", 0.95))


def _site_calibration() -> tuple[dict | None, dict | None]:
    """(threshold that a person accepted, threshold accepted for a different model and therefore not applied)."""
    site = _state.get("settings", {}).get("site_calibration")
    if not site:
        return None, None
    if site.get("model_version") != _model_version():
        return None, site
    return site, None


def _threshold_and_source() -> tuple[float, str]:
    """The threshold that a person accepted, otherwise the one the model came with. The app never changes it by itself."""
    site, _ = _site_calibration()
    if site:
        return site["threshold"], site.get("source", "site")
    return _state["config"]["triage_threshold"], "default"


# Where a suggested threshold comes from: cases confirmed in the worklist, or films uploaded on the Calibration page.
SOURCES = ("learned", "site")


def _aim() -> float:
    """The share of TB films to find: what the site chose with its threshold, otherwise the model's own aim."""
    site, _ = _site_calibration()
    return site["target_sensitivity"] if site else _target_sensitivity()


def _confirmed(source: str) -> tuple[list, float]:
    """The (label, score) pairs behind a suggestion, and the share of TB films it should find.

    Only scores of the model in service count: another model's scores are on another scale.
    """
    if source == "learned":
        return _store().labeled(_model_version()), _aim()
    films = _state["settings"].get("uploaded_films", {})
    if films.get("model_version") != _model_version():
        return [], _aim()
    return films["scores"], films["target_sensitivity"]


def _suggest(labeled: list, aim: float) -> dict:
    """Raises ValueError when there are too few films."""
    return recalibrate_threshold([label for label, _ in labeled], [p for _, p in labeled],
                                 model_threshold(_state["config"], aim), aim)


def _suggestion(source: str) -> dict | None:
    """The threshold that the site's films suggest, beside the one in use. None while there are too few films."""
    labeled, aim = _confirmed(source)
    try:
        new = _suggest(labeled, aim)
    except ValueError:
        return None
    now, _ = _threshold_and_source()
    waiting = _store().waiting(_model_version())
    return {**new, "source": source, "target_sensitivity": aim, "now": feedback_agreement(labeled, now),
            "waiting": {"films": len(waiting), "flagged_now": sum(p >= now for p in waiting),
                        "flagged": sum(p >= new["threshold"] for p in waiting)}}


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def _analyze(pil: Image.Image) -> dict:
    with _model_lock:
        return analyze_image(pil, _state["model"], _state["config"], _state["device"],
                             seg_model=_state.get("seg_model"), seg_config=_state.get("seg_config"),
                             ood_stats=_state.get("ood_stats"), lung_check=_state.get("lung_check"))


# The three requests that take films are plain `def`, not `async def`. FastAPI then runs them in a thread
# of their own, and the app keeps answering other readers while films are opened and scored.
def _read(upload: UploadFile) -> bytes:
    if (upload.size or 0) > MAX_UPLOAD_BYTES:
        raise UnreadableImage(f"Larger than {MAX_UPLOAD_BYTES // 2**20} MB")
    return upload.file.read()


def _intake(raw: bytes, filename: str, is_sample: bool = False) -> int:
    """Decode an upload, run the cheap quality checks, store the display film and queue it."""
    film = load_film(raw, filename)
    warnings = assess_quality(film.image) + film.warnings
    gray = film.image.convert("L")
    if max(gray.size) > DISPLAY_MAX_SIDE:
        gray.thumbnail((DISPLAY_MAX_SIDE, DISPLAY_MAX_SIDE), Image.LANCZOS)
    store = _store()
    case_id = store.create(filename, film.source_format, film.metadata, warnings, is_sample=is_sample,
                           width=gray.width, height=gray.height, status="receiving")
    gray.save(store.image_path(case_id, "original"))
    store.mark_queued(case_id)  # only now may the worker pick it up
    return case_id


def process_one() -> bool:
    """Score the oldest queued case. Returns False when the queue is empty."""
    store = _store()
    case = store.claim_next()
    if case is None:
        return False
    try:
        film = Image.open(store.image_path(case["id"], "original"))
        film.load()
        result = _analyze(film)
        Image.fromarray(heatmap_rgba(result["cam"], result["box"], film.size), mode="RGBA").save(
            store.image_path(case["id"], "heatmap"))
        Image.fromarray(result["model_input"]).save(store.image_path(case["id"], "model_input"))
        threshold, _ = _threshold_and_source()
        store.complete(case["id"], result["tb_probability"], threshold, result.get("unfamiliar"),
                       result.get("ood_distance"), case["warnings"], _model_version(), result.get("lung_changes"))
    except Exception as e:
        log.exception("scoring failed for case %s", case["id"])
        store.fail(case["id"], f"{e.__class__.__name__}: {e}")
    return True


def process_pending() -> int:
    n = 0
    while process_one():
        n += 1
    return n


def _wake_worker():
    if "wake" in _state:
        _state["wake"].set()


# ---------------------------------------------------------------------------
# response models
# ---------------------------------------------------------------------------
class ModelInfo(BaseModel):
    architecture: str
    version: str
    test_auc: float | None
    test_sensitivity_at_threshold: float
    test_specificity_at_threshold: float
    triage_threshold: float
    target_sensitivity: float
    lung_crop_enabled: bool
    ood_enabled: bool
    lung_check_enabled: bool
    active_threshold: float
    threshold_source: str
    site_calibration: dict | None  # the threshold that a person accepted, and the films behind it
    stale_site_calibration: dict | None = None  # accepted for a different model, so not applied
    external_validation: dict | None


class Case(BaseModel):
    id: int
    created_at: float
    filename: str
    source_format: str | None
    is_sample: bool
    patient_id: str | None
    accession: str | None
    study_date: str | None
    view_position: str | None
    patient_sex: str | None
    patient_age: str | None
    width: int | None
    height: int | None
    status: str
    error: str | None
    probability: float | None
    threshold: float
    flagged: bool
    borderline: bool
    unfamiliar: bool | None
    ood_distance: float | None
    lung_changes: bool | None  # second check; None on films flagged as TB and films it has not seen
    warnings: list[str]
    model_version: str | None
    scored_at: float | None
    review_label: int | None
    review_note: str | None
    reviewer: str | None
    reviewed_at: float | None


class CaseList(BaseModel):
    cases: list[Case]
    counts: dict
    threshold: float
    threshold_source: str


class UploadResult(BaseModel):
    created: list[Case]
    rejected: list[dict]


class ReviewIn(BaseModel):
    label: int | None  # 1 = confirmed TB, 0 = not TB, null = clear
    note: str | None = None
    reviewer: str | None = None


def _case_out(row: dict, threshold: float) -> Case:
    if row["status"] == "receiving":  # transient; clients only need to know it is waiting
        row = {**row, "status": "queued"}
    p = row["probability"]
    done = row["status"] == "done" and p is not None
    flagged = bool(done and p >= threshold)
    if flagged or not done:  # the second check only speaks about films that are not flagged as TB
        row = {**row, "lung_changes": None}
    return Case(**{k: row[k] for k in Case.model_fields if k in row and k not in ("threshold", "flagged", "borderline")},
                threshold=threshold, flagged=flagged,
                borderline=bool(done and is_borderline(p, threshold)))


# ---------------------------------------------------------------------------
# model + settings
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    store = _state.get("store")
    return {"status": "ok", "model_loaded": "model" in _state, "error": _state.get("error"),
            "queue": store.counts() if store else None}


def _external_summary() -> dict | None:
    if not MODEL_CARD.exists():
        return None
    card = json.loads(MODEL_CARD.read_text())
    return {k: {"n": v["n"], "auc": v.get("auc"), "auc_ci95": v.get("auc_ci95")}
            for k, v in card.items() if k != "internal_test" and isinstance(v, dict) and "n" in v}


@app.get("/api/model-info", response_model=ModelInfo)
def model_info():
    _require_model()
    threshold, source = _threshold_and_source()
    config = _state["config"]
    return ModelInfo(
        architecture=config["architecture"],
        version=_model_version(),
        test_auc=config.get("test_auc"),
        test_sensitivity_at_threshold=config["test_sensitivity_at_threshold"],
        test_specificity_at_threshold=config["test_specificity_at_threshold"],
        triage_threshold=config["triage_threshold"],
        target_sensitivity=_target_sensitivity(),
        lung_crop_enabled=_state.get("seg_model") is not None,
        ood_enabled=_state.get("ood_stats") is not None,
        lung_check_enabled=_state.get("lung_check") is not None,
        active_threshold=threshold,
        threshold_source=source,
        site_calibration=_site_calibration()[0],
        stale_site_calibration=_site_calibration()[1],
        external_validation=_external_summary(),
    )


@app.get("/api/model-card")
def model_card():
    _require_model()
    card = json.loads(MODEL_CARD.read_text()) if MODEL_CARD.exists() else None
    previous = json.loads(PREVIOUS_CARD.read_text()) if PREVIOUS_CARD.exists() else None
    check = _state.get("lung_check")
    return {"config": _state["config"], "evaluation": card, "previous": previous,
            "lung_check": check and {k: check[k] for k in ("tb_model", "trained_on", "results")}}


@app.post("/api/recalibrate")
def recalibrate(
    tb_files: list[UploadFile] = File(...),
    normal_files: list[UploadFile] = File(...),
    target_sensitivity: float = Form(0.95),
):
    """Score this site's own confirmed TB / normal films. They suggest a threshold; accept_threshold() puts it into use."""
    _require_model()
    scores, skipped = [], 0
    for label, uploads in ((1, tb_files), (0, normal_files)):
        for upload in uploads:
            try:
                film = load_film(_read(upload), upload.filename or "")
            except UnreadableImage:
                skipped += 1
                continue
            scores.append((label, _analyze(film.image)["tb_probability"]))
    try:
        _suggest(scores, target_sensitivity)
    except ValueError as e:
        raise HTTPException(400, str(e))
    _state["settings"]["uploaded_films"] = {"scores": scores, "target_sensitivity": target_sensitivity,
                                            "model_version": _model_version()}
    _save_settings(_state["settings"])
    return {**_suggestion("site"), "skipped": skipped}


@app.delete("/api/recalibrate", status_code=204)
def discard_uploaded_films():
    """Forget the scores of the uploaded films, and with them the threshold they suggest."""
    _state.get("settings", {}).pop("uploaded_films", None)
    _save_settings(_state.get("settings", {}))


class AcceptIn(BaseModel):
    source: Literal["learned", "site"]
    threshold: float  # as the person saw it
    accepted_by: str | None = None


@app.put("/api/threshold", status_code=204)
def accept_threshold(body: AcceptIn):
    """Put a suggested threshold into use."""
    _require_model()
    new = _suggestion(body.source)
    if new is None or abs(new["threshold"] - body.threshold) > 1e-9:
        raise HTTPException(409, "The suggestion has changed in the meantime. Look at the new one first.")
    settings = _state["settings"]
    settings["site_calibration"] = {k: v for k, v in new.items() if k not in ("now", "waiting")} | {
        "calibrated_at": time.time(), "accepted_by": body.accepted_by, "model_version": _model_version()}
    if body.source == "site":
        settings.pop("uploaded_films")
    _save_settings(settings)


@app.delete("/api/threshold", status_code=204)
def reset_threshold():
    """Back to the threshold the model came with."""
    _state.get("settings", {}).pop("site_calibration", None)
    _save_settings(_state.get("settings", {}))


# ---------------------------------------------------------------------------
# worklist
# ---------------------------------------------------------------------------
@app.post("/api/cases", response_model=UploadResult)
def upload_cases(files: list[UploadFile] = File(...)):
    _require_model()
    created, rejected = [], []
    threshold, _ = _threshold_and_source()
    for upload in files:
        name = upload.filename or "film"
        try:
            case_id = _intake(_read(upload), name)
        except UnreadableImage as e:
            rejected.append({"filename": name, "error": str(e)})
            continue
        created.append(_case_out(_store().get(case_id), threshold))
    _wake_worker()
    return UploadResult(created=created, rejected=rejected)


@app.post("/api/cases/samples", response_model=UploadResult)
def load_sample_cases():
    """Queue the built-in sample films (external hospital set, never trained on)."""
    _require_model()
    created = []
    threshold, _ = _threshold_and_source()
    for i, c in enumerate(_demo_cases(), start=1):
        case_id = _intake(Path(c["path"]).read_bytes(), f"Sample film {i:02d}", is_sample=True)
        created.append(_case_out(_store().get(case_id), threshold))
    _wake_worker()
    return UploadResult(created=created, rejected=[])


@app.get("/api/cases", response_model=CaseList)
def list_cases():
    store = _store()
    _require_model()
    threshold, source = _threshold_and_source()
    return CaseList(cases=[_case_out(r, threshold) for r in store.all()], counts=store.counts(),
                    threshold=threshold, threshold_source=source)


def _cell(text: str | None) -> str:
    """Text for the CSV export. Spreadsheets run a cell that starts with = + - or @ as a formula, and file
    names, DICOM tags and notes can start that way, so put an apostrophe before it. The same after a
    separator, because Excel splits cells at ; in some regions, South Africa included."""
    return re.sub(r"(^|[;,\t\r\n])(\s*)(?=[=+\-@])", r"\1\2'", text or "")


@app.get("/api/cases/export.csv")
def export_cases():
    _require_model()
    threshold, source = _threshold_and_source()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["case_id", "received", "filename", "patient_id", "accession", "tb_probability", "threshold",
                "threshold_source", "flagged", "borderline", "unfamiliar", "warnings", "review", "reviewer",
                "reviewed", "note", "model_version", "sample", "lung_changes"])
    for r in _store().all():
        c = _case_out(r, threshold)
        # A film without a score is not "not flagged": leave the cells empty.
        score, flagged, borderline = (f"{c.probability:.4f}", c.flagged, c.borderline) if c.status == "done" else ("", "", "")
        w.writerow([c.id, time.strftime("%Y-%m-%d %H:%M", time.localtime(c.created_at)), _cell(c.filename),
                    _cell(c.patient_id), _cell(c.accession), score,
                    f"{threshold:.4f}", source, flagged, borderline, c.unfamiliar, _cell("; ".join(c.warnings)),
                    {1: "TB", 0: "Not TB"}.get(c.review_label, ""), _cell(c.reviewer),
                    "" if c.reviewed_at is None else time.strftime("%Y-%m-%d %H:%M", time.localtime(c.reviewed_at)),
                    _cell(c.review_note), c.model_version or "", c.is_sample, c.lung_changes])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="tb_triage_worklist.csv"'})


@app.post("/api/cases/rescore")
def rescore_all():
    """Re-score every case with the current model (e.g. after an upgrade). Reviews are kept."""
    _require_model()
    n = _store().requeue_all_scored()
    _wake_worker()
    return {"requeued": n}


@app.delete("/api/cases/samples")
def delete_sample_cases():
    return {"deleted": _store().delete_samples()}


@app.get("/api/cases/{case_id}", response_model=Case)
def get_case(case_id: int):
    row = _store().get(case_id)
    if row is None:
        raise HTTPException(404, "Unknown case")
    _require_model()
    return _case_out(row, _threshold_and_source()[0])


@app.get("/api/cases/{case_id}/image/{kind}")
def case_image(case_id: int, kind: str):
    if kind not in ("original", "heatmap", "model_input"):
        raise HTTPException(404, "Unknown image kind")
    path = _store().image_path(case_id, kind)
    if not path.exists():
        raise HTTPException(404, "Image not available")
    return FileResponse(path, media_type="image/png")


@app.put("/api/cases/{case_id}/review", response_model=Case)
def review_case(case_id: int, body: ReviewIn):
    store = _store()
    try:
        store.set_review(case_id, body.label, body.note, body.reviewer)
    except KeyError:
        raise HTTPException(404, "Unknown case")
    except ValueError as e:
        raise HTTPException(400, str(e))
    return get_case(case_id)


@app.delete("/api/cases/{case_id}", status_code=204)
def delete_case(case_id: int):
    if not _store().delete(case_id):
        raise HTTPException(404, "Unknown case")


# ---------------------------------------------------------------------------
# analytics
# ---------------------------------------------------------------------------
@app.get("/api/insights")
def insights():
    """How the app does in use: agreement with reviewers, drift, volume, turnaround, and the thresholds that
    the site's confirmed films suggest."""
    store = _store()
    scans = store.scans()
    labeled = store.labeled(_model_version() if "config" in _state else None)
    real = [c for c in store.all() if not c["is_sample"]]
    n_tb = sum(1 for label, _ in labeled if label == 1)
    n_normal = len(labeled) - n_tb
    out = {
        "n_scans": len(scans),
        "threshold_source": None,
        "agreement": None,
        "drift": detect_drift(scans),
        "arrival_forecast": forecast_arrivals(scans),
        "labeled": {"tb": n_tb, "not_tb": n_normal},
        "needed": {"tb": tb_films_needed(_aim()), "not_tb": MIN_PER_CLASS},  # before they suggest a threshold
        "suggestions": [],
        "daily_volume": daily_volume(real, days=30),
        "score_histogram": score_histogram(real),
        "turnaround": None,
    }
    if "config" in _state:
        threshold, source = _threshold_and_source()
        out.update(threshold_source=source, threshold=threshold,
                   agreement=feedback_agreement(labeled, threshold),
                   drift=detect_drift(scans, threshold=threshold),
                   turnaround=review_turnaround(real, threshold),
                   suggestions=[s for s in map(_suggestion, SOURCES) if s])
    return out


# ---------------------------------------------------------------------------
# sample films + legacy single-shot API (kept for scripts and older clients)
# ---------------------------------------------------------------------------
def _demo_cases() -> list[dict]:
    """The first few films of the external Montgomery set, whatever the model makes of them."""
    if "demo" not in _state:
        cases: list[dict] = []
        if DEMO_MANIFEST.exists():
            with open(DEMO_MANIFEST, newline="") as f:
                rows = [r for r in csv.DictReader(f) if Path(r["filepath"]).exists()]
            for label, n in DEMO_PER_CLASS.items():
                cases += [r for r in rows if r["label"] == label][:n]
        _state["demo"] = [{"id": i, "path": r["filepath"], "label_name": r["label_name"]}
                          for i, r in enumerate(cases)]
    return _state["demo"]


class DemoCase(BaseModel):
    id: int
    label_name: str


@app.get("/api/demo-cases", response_model=list[DemoCase])
def demo_cases():
    return [DemoCase(id=c["id"], label_name=c["label_name"]) for c in _demo_cases()]


@app.get("/api/demo-cases/{case_id}/image")
def demo_case_image(case_id: int):
    cases = _demo_cases()
    if not 0 <= case_id < len(cases):
        raise HTTPException(404, "Unknown demo case")
    return FileResponse(cases[case_id]["path"])


def _to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"


class TriageResult(BaseModel):
    filename: str
    tb_probability: float
    threshold: float
    flagged_for_priority_review: bool
    borderline: bool
    unfamiliar: bool | None  # None when no OOD detector is fitted
    ood_distance: float | None
    lung_changes: bool | None  # as in Case
    quality_warnings: list[str]
    site_calibrated: bool
    threshold_source: str
    scan_id: int | None
    original_image: str
    overlay_image: str


@app.post("/api/triage", response_model=list[TriageResult])
def triage(files: list[UploadFile] = File(...), log: bool = True):
    """Synchronous scoring of a batch, returned inline. With log=true each film is
    also recorded in the worklist (scan_id = case id) so /api/feedback can label it."""
    _require_model()
    results: list[TriageResult] = []
    threshold, threshold_source = _threshold_and_source()
    for upload in files:
        name = upload.filename or "image.png"
        try:
            film = load_film(_read(upload), name)
        except UnreadableImage:
            continue
        warnings = assess_quality(film.image) + film.warnings
        result = _analyze(film.image)
        p = result["tb_probability"]
        model_input = result["model_input"].astype(np.float32) / 255.0
        overlay = show_cam_on_image(np.dstack([model_input] * 3), result["cam"], use_rgb=True)

        scan_id = None
        if log:
            store = _store()
            gray = film.image.convert("L")
            scan_id = store.create(name, film.source_format, film.metadata, warnings,
                                   width=gray.width, height=gray.height, status="receiving")
            gray.save(store.image_path(scan_id, "original"))
            store.complete(scan_id, p, threshold, result.get("unfamiliar"), result.get("ood_distance"),
                           warnings, _model_version(), result.get("lung_changes"))

        results.append(TriageResult(
            filename=name, tb_probability=p, threshold=threshold, flagged_for_priority_review=p >= threshold,
            borderline=is_borderline(p, threshold), unfamiliar=result.get("unfamiliar"),
            ood_distance=result.get("ood_distance"),
            lung_changes=None if p >= threshold else result.get("lung_changes"), quality_warnings=warnings,
            site_calibrated=threshold_source != "default", threshold_source=threshold_source, scan_id=scan_id,
            original_image=_to_data_url(film.image.convert("RGB")), overlay_image=_to_data_url(Image.fromarray(overlay)),
        ))
    if not results:
        raise HTTPException(400, "No valid images were scored.")
    return results


class FeedbackIn(BaseModel):
    scan_id: int
    label: int  # 1 = reviewer confirmed TB, 0 = reviewer confirmed not TB


@app.post("/api/feedback", status_code=204)
def submit_feedback(body: FeedbackIn = Body(...)):
    if body.label not in (0, 1):
        raise HTTPException(400, "label must be 0 or 1")
    try:
        _store().set_review(body.scan_id, body.label)
    except KeyError:
        raise HTTPException(404, "Unknown scan")


# Serve the built React app from the same origin, so one command runs everything:
#   (cd frontend && npm run build) && uvicorn backend.main:app --port 8000
# Mounted last so it never shadows the /api routes.
_FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=_FRONTEND_DIST, html=True), name="frontend")
