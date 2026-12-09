"""FastAPI inference service.

Endpoints:
    GET  /         - the image viewer (static HTML/JS page)
    GET  /health   - liveness
    POST /predict  - upload a DICOM file, get back the predicted mask
                     as a base64 PNG plus basic stats

The model is a tiny UNet trained for a few steps on synthetic data at
first use. This is a demo: synthetic data only, not a clinical tool,
not for diagnosis.
"""

from __future__ import annotations

import io
import threading
from pathlib import Path

import pydicom
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .dicom_io import read_dicom
from .inference import (
    image_to_base64_png,
    mask_stats,
    mask_to_base64_png,
    predict_mask,
)
from .model import TinyUNet
from .train import train_demo

app = FastAPI(
    title="dicom-image-analysis (demo)",
    description=(
        "Demo DICOM segmentation service. Synthetic data only — "
        "not a clinical tool, not for diagnosis."
    ),
)

_model: TinyUNet | None = None
_model_lock = threading.Lock()
_VIEWER = Path(__file__).parent / "static" / "viewer.html"


def get_model() -> TinyUNet:
    """Return the demo model, training it briefly on synthetic data once."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = train_demo(steps=30)["model"]
    return _model


@app.get("/", response_class=FileResponse)
def viewer() -> FileResponse:
    return FileResponse(_VIEWER, media_type="text/html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "demo": True, "data": "synthetic only"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    contents = await file.read()
    try:
        ds = pydicom.dcmread(io.BytesIO(contents))
        pixels = ds.pixel_array.astype("float32")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"not a readable DICOM file: {exc}")
    max_value = float(pixels.max()) if pixels.size else 1.0
    if max_value > 0:
        pixels = pixels / max_value

    model = get_model()
    mask = predict_mask(model, pixels)
    return {
        "filename": file.filename,
        "rows": int(ds.Rows),
        "columns": int(ds.Columns),
        "modality": str(getattr(ds, "Modality", "")),
        "patient_name": str(getattr(ds, "PatientName", "")),
        "study_description": str(getattr(ds, "StudyDescription", "")),
        "image_png_base64": image_to_base64_png(pixels),
        "mask_png_base64": mask_to_base64_png(mask),
        "stats": mask_stats(mask),
    }
