"""Tests for synthetic DICOM generation and pydicom read-back."""

import pydicom

from dicom_image_analysis import generate_dataset, generate_dicom, read_dicom
from dicom_image_analysis.synthetic import (
    SYNTHETIC_PATIENT_ID,
    SYNTHETIC_PATIENT_NAME,
    make_synthetic_image,
)


def test_make_synthetic_image_shapes():
    image, mask = make_synthetic_image(size=32, seed=3)
    assert image.shape == (32, 32)
    assert mask.shape == (32, 32)
    assert image.dtype.name == "float32"
    assert image.min() >= 0.0 and image.max() <= 1.0
    assert set(mask.flatten().tolist()) <= {0, 1}
    assert mask.sum() > 0  # at least one shape was drawn


def test_make_synthetic_image_is_deterministic():
    image_a, mask_a = make_synthetic_image(size=32, seed=7)
    image_b, mask_b = make_synthetic_image(size=32, seed=7)
    assert (image_a == image_b).all()
    assert (mask_a == mask_b).all()


def test_generate_dicom_reads_back_with_pydicom(tmp_path):
    path = generate_dicom(tmp_path / "one.dcm", size=32, seed=1)
    ds = pydicom.dcmread(str(path))
    assert ds.Rows == 32 and ds.Columns == 32
    assert ds.pixel_array.shape == (32, 32)
    # Patient fields are synthetic placeholders only.
    assert str(ds.PatientName) == SYNTHETIC_PATIENT_NAME
    assert str(ds.PatientID) == SYNTHETIC_PATIENT_ID
    assert "SYNTHETIC" in str(ds.StudyDescription)


def test_read_dicom_returns_normalised_pixels_and_metadata(tmp_path):
    path = generate_dicom(tmp_path / "one.dcm", size=32, seed=2)
    data = read_dicom(path)
    assert data["pixels"].shape == (32, 32)
    assert data["pixels"].min() >= 0.0 and data["pixels"].max() <= 1.0
    assert data["rows"] == 32 and data["columns"] == 32
    assert data["patient_name"] == SYNTHETIC_PATIENT_NAME


def test_generate_dataset_writes_n_files(tmp_path):
    paths = generate_dataset(tmp_path / "data", count=3, size=32, seed=10)
    assert len(paths) == 3
    assert all(p.exists() and p.suffix == ".dcm" for p in paths)


def test_read_dicom_rejects_non_dicom(tmp_path):
    bad = tmp_path / "not_dicom.txt"
    bad.write_text("hello")
    try:
        read_dicom(bad)
    except Exception:
        return
    raise AssertionError("expected read_dicom to fail on a non-DICOM file")
