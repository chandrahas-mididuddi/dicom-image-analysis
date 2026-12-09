"""Tests for the tiny UNet: forward pass, short training, evaluation."""

import torch

from dicom_image_analysis import TinyUNet, evaluate, train_demo
from dicom_image_analysis.model import count_parameters


def test_unet_forward_pass_shape():
    model = TinyUNet()
    x = torch.randn(2, 1, 32, 32)
    out = model(x)
    assert out.shape == (2, 1, 32, 32)


def test_unet_is_small():
    assert count_parameters(TinyUNet()) < 100_000


def test_train_demo_runs_and_returns_losses():
    result = train_demo(steps=2, batch_size=2, size=32, seed=0)
    assert len(result["losses"]) == 2
    assert all(loss > 0 for loss in result["losses"])
    assert isinstance(result["model"], TinyUNet)


def test_evaluate_returns_iou_in_range():
    model = TinyUNet()
    scores = evaluate(model, count=4, size=32, seed=500)
    assert scores["n_images"] == 4
    assert 0.0 <= scores["mean_iou"] <= 1.0
