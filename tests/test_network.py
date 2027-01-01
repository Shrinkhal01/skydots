"""Tests for the trainable network. They need PyTorch, the YOLOX code and the weights (phase 3)."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="PyTorch is only needed for training")

from skydots import network

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "models/yolox_nano.pth"
ONNX = ROOT / "models/yolox_nano.onnx"

needs_files = pytest.mark.skipif(
    not (WEIGHTS.exists() and ONNX.exists() and network.YOLOX_FOLDER.exists()),
    reason="the weights or the YOLOX code are missing",
)


def random_photo():
    """A photo with noise, always the same."""
    return np.random.default_rng(0).integers(0, 255, (300, 500, 3), dtype=np.uint8)


def test_our_classes_are_taken_from_the_80_coco_classes():
    state = {"head.cls_preds.0.bias": torch.arange(80.0), "head.obj_preds.0.bias": torch.arange(1.0)}
    smaller = network.keep_our_classes(state)
    assert smaller["head.cls_preds.0.bias"].tolist() == [0, 1, 2, 3, 5, 7]
    assert smaller["head.obj_preds.0.bias"].tolist() == [0]


@needs_files
def test_before_training_the_network_finds_the_same_as_the_onnx_file():
    from skydots.detector import Detector
    model = network.build("nano", WEIGHTS)
    ours = network.TorchDetector(model, 416, "cpu").detect(random_photo(), 0.001)
    official = Detector(ONNX).detect(random_photo(), 0.001)
    assert len(official["scores"]) > 0
    assert ours["labels"].tolist() == official["labels"].tolist()
    assert np.allclose(ours["scores"], official["scores"], atol=1e-4)
    assert np.allclose(ours["boxes"], official["boxes"], atol=0.05)


@needs_files
def test_the_exported_file_works_in_the_normal_detector(tmp_path):
    from skydots.detector import Detector
    model = network.build("nano", WEIGHTS)
    network.export_onnx(model, 416, tmp_path / "six.onnx")
    exported = Detector(tmp_path / "six.onnx")
    assert exported.columns == [0, 1, 2, 3, 4, 5]
    before = network.TorchDetector(model, 416, "cpu").detect(random_photo(), 0.001)
    after = exported.detect(random_photo(), 0.001)
    assert np.allclose(before["scores"], after["scores"], atol=1e-4)
    assert np.allclose(before["boxes"], after["boxes"], atol=0.05)


@needs_files
def test_a_few_steps_on_one_picture_make_the_loss_smaller():
    torch.manual_seed(0)
    model = network.build("nano", WEIGHTS)
    images = torch.full((2, 3, 416, 416), 114.0)
    images[:, :, 100:140, 100:180] = 255.0
    targets = torch.tensor([[[4.0, 140.0, 120.0, 80.0, 40.0]]]).repeat(2, 1, 1)
    optimizer = network.make_optimizer(model, 0.002)
    model.train()
    losses = []
    for _ in range(8):
        loss = network.compute_loss(model, images, targets)["total"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.7 * losses[0]
