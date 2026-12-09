"""Tests for the FastAPI inference service, via TestClient."""

import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

from dicom_image_analysis.app import app
from dicom_image_analysis.synthetic import generate_dicom

client = TestClient(app)


def _dicom_bytes(tmp_path) -> bytes:
    return generate_dicom(tmp_path / "scan.dcm", size=32, seed=4).read_bytes()


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_viewer_page_serves_html():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "canvas" in response.text
    assert "synthetic" in response.text.lower()


def test_predict_returns_mask_png_and_stats(tmp_path):
    response = client.post(
        "/predict",
        files={"file": ("scan.dcm", _dicom_bytes(tmp_path), "application/dicom")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["rows"] == 32 and data["columns"] == 32
    assert data["patient_name"] == "SYNTHETIC^PATIENT"
    assert data["stats"]["total_pixels"] == 32 * 32
    assert 0 <= data["stats"]["foreground_fraction"] <= 1

    mask_png = base64.b64decode(data["mask_png_base64"])
    mask = Image.open(io.BytesIO(mask_png))
    assert mask.size == (32, 32)
    image_png = base64.b64decode(data["image_png_base64"])
    assert Image.open(io.BytesIO(image_png)).size == (32, 32)


def test_predict_rejects_non_dicom():
    response = client.post(
        "/predict", files={"file": ("bad.txt", b"not a dicom", "text/plain")}
    )
    assert response.status_code == 400
