"""DICOM ingestion: read a DICOM file with pydicom and return the pixel
data plus basic metadata as plain Python values.
"""

from __future__ import annotations

import os

import numpy as np
import pydicom
import torch


def read_dicom(path: str | os.PathLike) -> dict:
    """Read a DICOM file.

    Returns a dict with ``pixels`` (float32 array scaled to [0, 1]),
    ``rows``, ``columns``, ``modality``, ``patient_name``,
    ``patient_id`` and ``study_description``. Raises
    ``pydicom.errors.InvalidDicomError`` for non-DICOM input.
    """
    ds = pydicom.dcmread(str(path))
    pixels = ds.pixel_array.astype(np.float32)
    max_value = float(pixels.max()) if pixels.size else 1.0
    if max_value > 0:
        pixels = pixels / max_value
    return {
        "pixels": np.clip(pixels, 0.0, 1.0),
        "rows": int(ds.Rows),
        "columns": int(ds.Columns),
        "modality": str(getattr(ds, "Modality", "")),
        "patient_name": str(getattr(ds, "PatientName", "")),
        "patient_id": str(getattr(ds, "PatientID", "")),
        "study_description": str(getattr(ds, "StudyDescription", "")),
        "sop_instance_uid": str(getattr(ds, "SOPInstanceUID", "")),
    }


def load_image_tensor(path: str | os.PathLike) -> torch.Tensor:
    """Read a DICOM file and return a ``(1, 1, H, W)`` float tensor."""
    data = read_dicom(path)
    array = torch.from_numpy(data["pixels"])
    return array.unsqueeze(0).unsqueeze(0)
