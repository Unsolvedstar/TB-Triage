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
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from src.infer import load_model_and_config, run_triage
from src.lung_crop import load_segmentation_model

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

    _state.update(
        model=model, config=config, device=device,
        seg_model=seg_model, seg_config=seg_config,
    )


def _to_data_url(image_bytes: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(image_bytes).decode()}"


class ModelInfo(BaseModel):
    architecture: str
    test_auc: float
    test_sensitivity_at_threshold: float
    test_specificity_at_threshold: float
    triage_threshold: float
    target_sensitivity: float
    lung_crop_enabled: bool


class TriageResult(BaseModel):
    filename: str
    tb_probability: float
    threshold: float
    flagged_for_priority_review: bool
    original_image: str
    overlay_image: str


@app.get("/api/model-info", response_model=ModelInfo)
def model_info():
    if "config" not in _state:
        raise HTTPException(503, _state.get("error", "Model not loaded"))
    config = _state["config"]
    return ModelInfo(
        architecture=config["architecture"],
        test_auc=config["test_auc"],
        test_sensitivity_at_threshold=config["test_sensitivity_at_threshold"],
        test_specificity_at_threshold=config["test_specificity_at_threshold"],
        triage_threshold=config["triage_threshold"],
        target_sensitivity=config["target_sensitivity"],
        lung_crop_enabled=_state.get("seg_model") is not None,
    )


@app.post("/api/triage", response_model=list[TriageResult])
async def triage(files: list[UploadFile] = File(...)):
    if "model" not in _state:
        raise HTTPException(503, _state.get("error", "Model not loaded"))

    results: list[TriageResult] = []
    for upload in files:
        raw = await upload.read()

        try:
            Image.open(io.BytesIO(raw)).verify()
        except UnidentifiedImageError:
            continue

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
            threshold=result["threshold"],
            flagged_for_priority_review=result["flagged_for_priority_review"],
            original_image=_to_data_url(original_buf.getvalue()),
            overlay_image=_to_data_url(overlay_buf.getvalue()),
        ))

    if not results:
        raise HTTPException(400, "No valid images were scored.")
    return results
