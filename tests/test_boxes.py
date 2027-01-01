import numpy as np
import pytest

from skydots.boxes import inside_share, iou_matrix, nms, sizes

NO_BOXES = np.zeros((0, 4), dtype=np.float32)


def test_iou_of_half_shifted_squares():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[5, 0, 15, 10], [0, 0, 10, 10], [20, 20, 30, 30]])
    # shared area 50, area together 100 + 100 - 50 = 150
    result = iou_matrix(a, b)
    assert result.shape == (1, 3)
    assert result[0] == pytest.approx([50 / 150, 1.0, 0.0])


def test_touching_boxes_share_nothing():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[10, 0, 20, 10]])
    assert iou_matrix(a, b)[0, 0] == 0.0


def test_inside_share_depends_on_the_order():
    small = np.array([[0, 0, 10, 10]])
    large = np.array([[0, 0, 20, 20]])
    assert inside_share(small, large)[0, 0] == pytest.approx(1.0)
    assert inside_share(large, small)[0, 0] == pytest.approx(0.25)


def test_box_without_area_gives_zero_and_not_nan():
    point = np.array([[5, 5, 5, 5]])
    assert iou_matrix(point, point)[0, 0] == 0.0
    assert inside_share(point, point)[0, 0] == 0.0


def test_empty_lists_keep_their_shape():
    two = np.array([[0, 0, 1, 1], [2, 2, 3, 3]])
    assert iou_matrix(NO_BOXES, two).shape == (0, 2)
    assert iou_matrix(two, NO_BOXES).shape == (2, 0)
    assert inside_share(two, NO_BOXES).shape == (2, 0)


def test_nms_keeps_the_best_box_first():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]])
    scores = np.array([0.6, 0.9, 0.7])
    labels = np.array([0, 0, 0])
    # boxes 0 and 1: shared 90, together 110, IoU 0.82
    kept = nms(boxes, scores, labels, 0.5)
    assert kept.tolist() == [1, 2]


def test_nms_does_not_mix_classes():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10]])
    kept = nms(boxes, np.array([0.6, 0.9]), np.array([0, 1]), 0.5)
    assert kept.tolist() == [1, 0]


def test_a_removed_box_cannot_remove_another_one():
    # neighbours: shared 70, together 130, IoU 0.54. First and third: 40 / 160 = 0.25
    boxes = np.array([[0, 0, 10, 10], [3, 0, 13, 10], [6, 0, 16, 10]])
    kept = nms(boxes, np.array([0.9, 0.8, 0.7]), np.array([0, 0, 0]), 0.5)
    assert kept.tolist() == [0, 2]


def test_nms_removes_only_above_the_limit():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 5]])
    # IoU is exactly 0.5
    kept = nms(boxes, np.array([0.9, 0.8]), np.array([0, 0]), 0.5)
    assert kept.tolist() == [0, 1]


def test_nms_with_zero_boxes():
    kept = nms(NO_BOXES, np.zeros(0), np.zeros(0, dtype=np.int64), 0.5)
    assert kept.shape == (0,)
    assert kept.dtype == np.int64


def test_size_is_the_side_of_a_square_with_the_same_area():
    assert sizes([[0, 0, 4, 9], [10, 10, 15, 15]]).tolist() == [6.0, 5.0]
    assert sizes(NO_BOXES).tolist() == []
