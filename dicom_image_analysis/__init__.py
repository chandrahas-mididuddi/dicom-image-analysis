"""dicom-image-analysis: a small demo pipeline for DICOM ingestion,
synthetic image generation, and PyTorch segmentation.

Everything here runs on SYNTHETIC data only. This is a demo, not a
clinical tool: it is not for diagnosis and has no clinical validity.

Public API:
    generate_dicom, generate_dataset, make_synthetic_image
    read_dicom, load_image_tensor
    TinyUNet
    train_demo, evaluate
    predict_mask, mask_to_png_bytes, mask_stats
    process_folder
"""

from .batch import process_folder
from .dicom_io import load_image_tensor, read_dicom
from .inference import mask_stats, mask_to_png_bytes, predict_mask
from .model import TinyUNet
from .synthetic import generate_dataset, generate_dicom, make_synthetic_image
from .train import evaluate, train_demo

__all__ = [
    "generate_dicom",
    "generate_dataset",
    "make_synthetic_image",
    "read_dicom",
    "load_image_tensor",
    "TinyUNet",
    "train_demo",
    "evaluate",
    "predict_mask",
    "mask_to_png_bytes",
    "mask_stats",
    "process_folder",
]

__version__ = "0.1.0"
