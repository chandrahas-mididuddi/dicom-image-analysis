"""Synthetic DICOM generation.

Every file produced here is made up: a small grey image with one or two
simple geometric shapes (a disc and/or a rectangle) drawn on a noisy
background. The shapes are the "structures" the segmentation model
learns to find. No real patient data, no real scans, no clinical
content of any kind.

Patient fields in the files are fixed synthetic placeholders
(``SYNTHETIC^PATIENT`` / ``SYNTH-0001``) so a generated file can never
be mistaken for a real person's record.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import (
    ExplicitVRLittleEndian,
    SecondaryCaptureImageStorage,
    generate_uid,
)

SYNTHETIC_PATIENT_NAME = "SYNTHETIC^PATIENT"
SYNTHETIC_PATIENT_ID = "SYNTH-0001"


def make_synthetic_image(
    size: int = 64, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(image, mask)`` for one synthetic scan.

    The image is a float32 array in [0, 1]; the mask is a uint8 array
    with 1 where a shape was drawn and 0 elsewhere.
    """
    rng = np.random.default_rng(seed)
    image = rng.normal(loc=0.25, scale=0.08, size=(size, size)).astype(np.float32)
    image = np.clip(image, 0.0, 1.0)
    mask = np.zeros((size, size), dtype=np.uint8)

    yy, xx = np.mgrid[0:size, 0:size]

    # Disc ("structure" one).
    cx, cy = int(rng.integers(size // 4, 3 * size // 4)), int(
        rng.integers(size // 4, 3 * size // 4)
    )
    radius = int(rng.integers(max(4, size // 8), max(5, size // 4)))
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2
    image[disc] = np.clip(image[disc] + 0.5, 0.0, 1.0)
    mask[disc] = 1

    # Rectangle ("structure" two), drawn about half the time.
    if rng.random() < 0.5:
        x0 = int(rng.integers(0, size // 2))
        y0 = int(rng.integers(0, size // 2))
        w = int(rng.integers(4, size // 3))
        h = int(rng.integers(4, size // 3))
        rect = np.zeros((size, size), dtype=bool)
        rect[y0 : y0 + h, x0 : x0 + w] = True
        image[rect] = np.clip(image[rect] + 0.4, 0.0, 1.0)
        mask[rect] = 1

    return image, mask


def generate_dicom(path: str | os.PathLike, size: int = 64, seed: int = 0) -> Path:
    """Write one synthetic DICOM file and return its path."""
    image, mask = make_synthetic_image(size=size, seed=seed)
    pixels = (image * 4095).astype(np.uint16)

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(
        str(path), {}, file_meta=file_meta, preamble=b"\0" * 128
    )
    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "OT"  # Other: this is synthetic demo data, not a real modality
    ds.PatientName = SYNTHETIC_PATIENT_NAME
    ds.PatientID = SYNTHETIC_PATIENT_ID
    ds.StudyDescription = "SYNTHETIC DEMO DATA - NOT A REAL SCAN"
    ds.SeriesDescription = "Synthetic shapes demo"
    ds.Rows = size
    ds.Columns = size
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelData = pixels.tobytes()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=False)
    return path


def generate_dataset(
    directory: str | os.PathLike, count: int = 8, size: int = 64, seed: int = 0
) -> list[Path]:
    """Write ``count`` synthetic DICOM files into ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(count):
        paths.append(
            generate_dicom(directory / f"synthetic_{i:03d}.dcm", size=size, seed=seed + i)
        )
    return paths


def mask_for_seed(size: int = 64, seed: int = 0) -> np.ndarray:
    """Return just the ground-truth mask for a given seed (for training)."""
    _, mask = make_synthetic_image(size=size, seed=seed)
    return mask
