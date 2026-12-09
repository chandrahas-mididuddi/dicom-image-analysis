"""Inference helpers: run the model on one image and turn the predicted
mask into a PNG.
"""

from __future__ import annotations

import base64
import io

import numpy as np
import torch
from PIL import Image

from .model import TinyUNet


def predict_mask(model: TinyUNet, image: np.ndarray) -> np.ndarray:
    """Run ``model`` on a ``(H, W)`` float image in [0, 1].

    Returns a uint8 ``(H, W)`` mask with 1 for predicted foreground.
    """
    model.eval()
    x = torch.from_numpy(np.asarray(image, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        prob = torch.sigmoid(model(x)).squeeze(0).squeeze(0).numpy()
    return (prob > 0.5).astype(np.uint8)


def mask_stats(mask: np.ndarray) -> dict:
    """Basic counts for a mask: total pixels, foreground pixels, fraction."""
    total = int(mask.size)
    foreground = int((mask > 0).sum())
    return {
        "total_pixels": total,
        "foreground_pixels": foreground,
        "foreground_fraction": foreground / total if total else 0.0,
    }


def mask_to_png_bytes(mask: np.ndarray) -> bytes:
    """Encode a binary mask as a small black-and-white PNG."""
    image = Image.fromarray((np.asarray(mask) > 0).astype(np.uint8) * 255, mode="L")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def mask_to_base64_png(mask: np.ndarray) -> str:
    return base64.b64encode(mask_to_png_bytes(mask)).decode("ascii")


def image_to_base64_png(image: np.ndarray) -> str:
    """Encode a float [0, 1] greyscale image as a base64 PNG."""
    pixels = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="L").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")
