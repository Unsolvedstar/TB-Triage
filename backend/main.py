"""
FastAPI backend for the TB screening triage web app.

Wraps the existing PyTorch pipeline (src/infer.py, src/lung_crop.py) behind
an HTTP API. The TypeScript frontend never touches the model directly -- it
only talks to /api/model-info and /api/triage.

Run (from repo root):
    uvicorn backend.main:app --reload --port 8000
"""
import base64
import io
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import csv

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from src.infer import load_model_and_config, run_triage, score_image
from src.lung_crop import load_segmentation_model
from src.feedback_store import DEFAULT_PATH as FEEDBACK_DB, FeedbackStore
from src.insights import (
    detect_drift, feedback_agreement, forecast_arrivals, learned_calibration,
)
from src.ood import load_stats as load_ood_stats
from src.quality import assess_quality, is_borderline
from src.recalibrate import MIN_PER_CLASS, recalibrate_threshold

DEMO_MANIFEST = Path("data/processed/pakistan_eval_manifest.csv")
DEMO_PER_CLASS = 4

app = FastAPI(title="TB Screening Triage API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_state: dict = {}


@app.on_event("startup")
def load_models():
    _state["store"] = FeedbackStore(FEEDBACK_DB)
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

    _state["ood_stats"] = load_ood_stats()
    _state.update(
        model=model, config=config, device=device,
        seg_model=seg_model, seg_config=seg_config,
    )


def _to_data_url(image_bytes: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(image_bytes).decode()}"


def _learned() -> dict | None:
    """Threshold re-tuned from reviewer-confirmed outcomes (None until enough of both classes)."""
    return learned_calibration(
        _state["store"].labeled(), _state["config"]["target_sensitivity"]
    )


def _threshold_and_source() -> tuple[float, str]:
    """Priority: explicit site calibration upload > learned from feedback > training default."""
    site = _state.get("site_calibration")
    if site:
        return site["threshold"], "site"
    learned = _learned()
    if learned:
        return learned["threshold"], "learned"
    return _state["config"]["triage_threshold"], "default"


def _demo_cases() -> list[dict]:
    """A few fixed films from the external (Pakistan) set, so the demo is not on training-source data."""
    if "demo" not in _state:
        cases: list[dict] = []
        if DEMO_MANIFEST.exists():
            with open(DEMO_MANIFEST, newline="") as f:
                rows = [r for r in csv.DictReader(f) if Path(r["filepath"]).exists()]
            for label in ("1", "0"):
                cases += [r for r in rows if r["label"] == label][:DEMO_PER_CLASS]
        _state["demo"] = [{"id": i, "path": r["filepath"], "label_name": r["label_name"]}
                          for i, r in enumerate(cases)]
    return _state["demo"]


class ModelInfo(BaseModel):
    architecture: str
    test_auc: float
    test_sensitivity_at_threshold: float
    test_specificity_at_threshold: float
    triage_threshold: float
    target_sensitivity: float
    lung_crop_enabled: bool
    active_threshold: float
    threshold_source: str
    site_calibration: dict | None
    learned_calibration: dict | None


class DemoCase(BaseModel):
    id: int
    label_name: str


class RecalibrationResult(BaseModel):
    threshold: float
    sensitivity: float
    specificity: float
    n_tb: int
    n_normal: int
    target_sensitivity: float


class TriageResult(BaseModel):
    filename: str
    tb_probability: float
    threshold: float
    flagged_for_priority_review: bool
    borderline: bool
    unfamiliar: bool | None  # None when no OOD detector is fitted
    ood_distance: float | None
    quality_warnings: list[str]
    site_calibrated: bool
    threshold_source: str
    scan_id: int | None
    original_image: str
    overlay_image: str


@app.get("/api/model-info", response_model=ModelInfo)
def model_info():
    if "config" not in _state:
        raise HTTPException(503, _state.get("error", "Model not loaded"))
    threshold, source = _threshold_and_source()
    config = _state["config"]
    return ModelInfo(
        architecture=config["architecture"],
        test_auc=config["test_auc"],
        test_sensitivity_at_threshold=config["test_sensitivity_at_threshold"],
        test_specificity_at_threshold=config["test_specificity_at_threshold"],
        triage_threshold=config["triage_threshold"],
        target_sensitivity=config["target_sensitivity"],
        lung_crop_enabled=_state.get("seg_model") is not None,
        active_threshold=threshold,
        threshold_source=source,
        site_calibration=_state.get("site_calibration"),
        learned_calibration=_learned(),
    )


class FeedbackIn(BaseModel):
    scan_id: int
    label: int  # 1 = reviewer confirmed TB, 0 = reviewer confirmed not TB


@app.post("/api/feedback", status_code=204)
def submit_feedback(body: FeedbackIn):
    if "store" not in _state:
        raise HTTPException(503, "Not ready")
    try:
        _state["store"].add_feedback(body.scan_id, body.label)
    except KeyError:
        raise HTTPException(404, "Unknown scan")
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/insights")
def insights():
    """What the app has learned from use: feedback agreement, drift, and expected volume."""
    if "store" not in _state:
        raise HTTPException(503, "Not ready")
    store = _state["store"]
    scans = store.scans()
    labeled = store.labeled()
    threshold, source = _threshold_and_source()
    n_tb = sum(1 for label, _ in labeled if label == 1)
    n_normal = len(labeled) - n_tb
    return {
        "n_scans": len(scans),
        "threshold_source": source,
        "agreement": feedback_agreement(labeled, threshold),
        "drift": detect_drift(scans),
        "arrival_forecast": forecast_arrivals(scans),
        "labels_needed_to_learn": max(0, MIN_PER_CLASS - min(n_tb, n_normal)),
    }


@app.get("/api/demo-cases", response_model=list[DemoCase])
def demo_cases():
    return [DemoCase(id=c["id"], label_name=c["label_name"]) for c in _demo_cases()]


@app.get("/api/demo-cases/{case_id}/image")
def demo_case_image(case_id: int):
    cases = _demo_cases()
    if not 0 <= case_id < len(cases):
        raise HTTPException(404, "Unknown demo case")
    return FileResponse(cases[case_id]["path"])


@app.post("/api/recalibrate", response_model=RecalibrationResult)
async def recalibrate(
    tb_files: list[UploadFile] = File(...),
    normal_files: list[UploadFile] = File(...),
    target_sensitivity: float = Form(0.95),
):
    """Re-tune the flagging threshold on this site's own confirmed TB / normal films."""
    if "model" not in _state:
        raise HTTPException(503, _state.get("error", "Model not loaded"))

    y_true, y_prob = [], []
    for label, uploads in ((1, tb_files), (0, normal_files)):
        for upload in uploads:
            try:
                image = Image.open(io.BytesIO(await upload.read()))
                image.load()
            except (UnidentifiedImageError, OSError):
                continue
            y_prob.append(score_image(
                image, _state["model"], _state["device"],
                seg_model=_state.get("seg_model"), seg_config=_state.get("seg_config"),
            ))
            y_true.append(label)

    try:
        result = recalibrate_threshold(y_true, y_prob, target_sensitivity)
    except ValueError as e:
        raise HTTPException(400, str(e))
    result["target_sensitivity"] = target_sensitivity
    _state["site_calibration"] = result
    return RecalibrationResult(**result)


@app.delete("/api/recalibrate", status_code=204)
def reset_recalibration():
    _state.pop("site_calibration", None)


@app.post("/api/triage", response_model=list[TriageResult])
async def triage(files: list[UploadFile] = File(...), log: bool = True):
    if "model" not in _state:
        raise HTTPException(503, _state.get("error", "Model not loaded"))

    results: list[TriageResult] = []
    threshold, threshold_source = _threshold_and_source()
    for upload in files:
        raw = await upload.read()

        try:
            pil = Image.open(io.BytesIO(raw))
            pil.load()
        except (UnidentifiedImageError, OSError):
            continue
        quality_warnings = assess_quality(pil)

        suffix = Path(upload.filename or "image.png").suffix or ".png"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name

        try:
            result, overlay = run_triage(
                tmp_path,
                _state["model"],
                _state["config"],
                _state["device"],
                seg_model=_state.get("seg_model"),
                seg_config=_state.get("seg_config"),
                ood_stats=_state.get("ood_stats"),
            )
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        overlay_buf = io.BytesIO()
        Image.fromarray(overlay).save(overlay_buf, format="PNG")

        original_buf = io.BytesIO()
        Image.open(io.BytesIO(raw)).convert("RGB").save(original_buf, format="PNG")

        results.append(TriageResult(
            filename=upload.filename or "image.png",
            tb_probability=result["tb_probability"],
            threshold=threshold,
            flagged_for_priority_review=result["tb_probability"] >= threshold,
            borderline=is_borderline(result["tb_probability"], threshold),
            unfamiliar=result.get("unfamiliar"),
            ood_distance=result.get("ood_distance"),
            quality_warnings=quality_warnings,
            site_calibrated=threshold_source == "site",
            threshold_source=threshold_source,
            scan_id=(
                _state["store"].log_scan(
                    upload.filename or "image.png",
                    result["tb_probability"],
                    result["tb_probability"] >= threshold,
                )
                if log else None
            ),
            original_image=_to_data_url(original_buf.getvalue()),
            overlay_image=_to_data_url(overlay_buf.getvalue()),
        ))

    if not results:
        raise HTTPException(400, "No valid images were scored.")
    return results


# Serve the built React app from the same origin, so one command runs everything:
#   (cd frontend && npm run build) && uvicorn backend.main:app --port 8000
# Mounted last so it never shadows the /api routes.
_FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=_FRONTEND_DIST, html=True), name="frontend")
