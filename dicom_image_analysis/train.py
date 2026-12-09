"""Tiny training and evaluation loop on synthetic data only.

The dataset is generated on the fly from ``make_synthetic_image`` with
a fixed seed, so training is fully reproducible and needs no files on
disk. A handful of steps is enough for the demo: the shapes are simple
and the model is small.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .model import TinyUNet
from .synthetic import make_synthetic_image


def synthetic_batch(
    batch_size: int = 4, size: int = 64, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one batch ``(images, masks)`` of synthetic data."""
    images, masks = [], []
    for i in range(batch_size):
        image, mask = make_synthetic_image(size=size, seed=seed + i)
        images.append(torch.from_numpy(image).unsqueeze(0))
        masks.append(torch.from_numpy(mask).unsqueeze(0).float())
    return torch.stack(images), torch.stack(masks)


def _iou(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum().item()
    union = ((pred + target) > 0).float().sum().item()
    return intersection / union if union > 0 else 1.0


def train_demo(
    model: TinyUNet | None = None,
    steps: int = 5,
    batch_size: int = 4,
    size: int = 64,
    seed: int = 0,
    learning_rate: float = 0.01,
) -> dict:
    """Train for a few steps on synthetic data; return loss history.

    Returns ``{"losses": [...], "model": model}``. Runs on CPU.
    """
    model = model or TinyUNet()
    model.train()
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    # Foreground shapes cover only ~10% of pixels, so weight positive
    # pixels up; without this the model just predicts "background"
    # everywhere and the loss still looks fine.
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(8.0))
    losses: list[float] = []
    for step in range(steps):
        images, masks = synthetic_batch(
            batch_size=batch_size, size=size, seed=seed + step * batch_size
        )
        optimiser.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimiser.step()
        losses.append(float(loss.item()))
    return {"losses": losses, "model": model}


def evaluate(
    model: TinyUNet, count: int = 8, size: int = 64, seed: int = 1000
) -> dict:
    """Measure mean IoU of ``model`` on fresh synthetic images.

    The IoU is measured on synthetic geometric shapes only. It says how
    well the demo model finds circles and rectangles in made-up images;
    it is not a clinical accuracy figure.
    """
    model.eval()
    scores: list[float] = []
    with torch.no_grad():
        for i in range(count):
            image, mask = make_synthetic_image(size=size, seed=seed + i)
            x = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)
            prob = torch.sigmoid(model(x)).squeeze()
            target = torch.from_numpy(mask).float()
            scores.append(_iou(prob, target))
    return {
        "mean_iou": sum(scores) / len(scores),
        "n_images": count,
        "image_size": size,
    }
