"""Tests for the YOLOX detector: small steps by hand, then the real model."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from skydots.boxes import iou_matrix
from skydots.detector import Detector, class_columns, clip_to_photo, decode, letterbox, make_grid, pick

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/yolox_nano.onnx"  # from scripts/get_data.sh
# The reference photo lives in another repository, next to this one.
FIXTURE = ROOT.parent / "shrinkhal-portfolio-base/tests/fixtures/darkroom"

needs_model = pytest.mark.skipif(not MODEL.exists(), reason="the model file is missing")
needs_fixture = pytest.mark.skipif(not FIXTURE.exists(), reason="the reference photo is missing")


def test_letterbox_keeps_the_shape_and_fills_with_gray():
    photo = np.zeros((400, 800, 3), dtype=np.uint8)
    canvas, ratio = letterbox(photo, 416)
    assert ratio == pytest.approx(0.52)
    assert canvas.shape == (416, 416, 3)
    assert canvas[207, 415].tolist() == [0, 0, 0]
    assert canvas[208, 0].tolist() == [114, 114, 114]


def test_grid_has_one_cell_for_each_row_of_the_model():
    cells, strides = make_grid(416)
    assert len(cells) == 52 * 52 + 26 * 26 + 13 * 13
    assert len(strides) == 3549
    assert cells[53].tolist() == [1, 1]
    assert strides[0] == 8
    assert strides[52 * 52] == 16
    assert strides[-1] == 32


def test_a_coco_model_and_our_own_model_use_different_columns():
    assert class_columns(80) == [0, 1, 2, 3, 5, 7]  # COCO has its own order and 74 more classes
    assert class_columns(6) == [0, 1, 2, 3, 4, 5]


def test_decode_one_row_by_hand():
    raw = np.array([[0.5, 0.25, 1.2, 1.6]], dtype=np.float32)
    cells = np.array([[20, 10]], dtype=np.float32)
    strides = np.array([[16]], dtype=np.float32)
    x1, y1, x2, y2 = decode(raw, cells, strides)[0]
    assert (x1 + x2) / 2 == pytest.approx(328, abs=0.01)
    assert (y1 + y2) / 2 == pytest.approx(164, abs=0.01)
    assert x2 - x1 == pytest.approx(53.1, abs=0.1)
    assert y2 - y1 == pytest.approx(79.2, abs=0.1)


def test_one_row_can_give_two_classes():
    boxes = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], dtype=np.float32)
    class_scores = np.array([[0.9, 0.1, 0.4], [0.1, 0.2, 0.1]], dtype=np.float32)
    found = pick(boxes, class_scores, 0.3)
    assert found["labels"].tolist() == [0, 2]
    assert found["scores"].tolist() == pytest.approx([0.9, 0.4])
    assert found["boxes"].tolist() == [[0, 0, 10, 10], [0, 0, 10, 10]]


def test_same_class_on_the_same_place_is_kept_once():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 9]], dtype=np.float32)
    class_scores = np.array([[0.6], [0.8]], dtype=np.float32)
    found = pick(boxes, class_scores, 0.3)
    assert found["scores"].tolist() == pytest.approx([0.8])


def test_clip_cuts_boxes_and_drops_those_outside():
    found = {
        "boxes": np.array([[-5, -5, 20, 20], [120, 10, 130, 20]], dtype=np.float32),
        "scores": np.array([0.9, 0.8], dtype=np.float32),
        "labels": np.array([0, 1], dtype=np.int64),
    }
    clipped = clip_to_photo(found, width=100, height=50)
    assert clipped["boxes"].tolist() == [[0, 0, 20, 20]]
    assert clipped["labels"].tolist() == [0]


def read_reference():
    """Return the reference photo and its expected boxes, scores and labels."""
    photo = cv2.imread(str(FIXTURE / "fixture.jpg"))
    items = json.loads((FIXTURE / "expected.json").read_text())["boxes"]
    boxes = np.array([item["box"] for item in items])
    scores = np.array([item["score"] for item in items])
    labels = [item["label"] for item in items]
    return photo, boxes, scores, labels


@needs_model
@needs_fixture
def test_all_classes_agree_with_the_reference():
    """The reference was resized with Pillow, so this test gives the model the same pixels."""
    pillow_image = pytest.importorskip("PIL.Image")
    photo, boxes, scores, labels = read_reference()
    height, width = photo.shape[:2]
    ratio = 416 / width
    small_size = (416, int(height * ratio))
    small = pillow_image.fromarray(photo).resize(small_size, pillow_image.Resampling.BILINEAR)

    found = Detector(MODEL)._detect_coco(np.array(small), 0.3)

    assert found["labels"].tolist() == labels
    assert np.abs(found["boxes"] / ratio - boxes).max() < 1.5
    assert np.abs(found["scores"] - scores).max() < 0.001


@needs_model
@needs_fixture
def test_our_own_resize_finds_the_same_objects():
    """OpenCV resizes in another way than Pillow: edges move a little, objects stay the same."""
    photo, boxes, scores, labels = read_reference()
    found = Detector(MODEL)._detect_coco(photo, 0.3)
    assert found["labels"].tolist() == labels
    assert iou_matrix(found["boxes"], boxes).diagonal().min() > 0.95
    assert np.abs(found["scores"] - scores).max() < 0.02


@needs_model
@needs_fixture
def test_detect_leaves_out_other_classes():
    photo = cv2.imread(str(FIXTURE / "fixture.jpg"))
    found = Detector(MODEL).detect(photo, 0.3)
    assert found["boxes"].shape == (0, 4)
    assert found["scores"].shape == (0,)
    assert found["labels"].shape == (0,)


@needs_model
def test_input_size_and_times():
    detector = Detector(MODEL)
    assert detector.input_size == 416
    detector.detect(np.zeros((100, 200, 3), dtype=np.uint8), 0.05)
    assert sorted(detector.last_times) == ["decode", "network", "prepare"]
    assert detector.last_times["network"] > 0
