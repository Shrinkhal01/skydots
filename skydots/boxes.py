"""Basic geometry of boxes: overlap of two lists of boxes, and removing double boxes."""

import numpy as np


def iou_matrix(a, b):
    """Shared area divided by the area of both together, for every pair. Shape (n, m)."""
    shared = _shared_area(a, b)
    area_a = _area(a)[:, None]
    area_b = _area(b)[None, :]
    together = area_a + area_b - shared
    return _divide_or_zero(shared, together)


def inside_share(a, b):
    """Which part of each box in a lies inside each box in b. Shape (n, m)."""
    shared = _shared_area(a, b)
    area_a = _area(a)[:, None]
    return _divide_or_zero(shared, area_a)


def nms(boxes, scores, labels, iou_limit):
    """Keep the best box of each object. Returns the kept indices, best score first."""
    boxes = _as_boxes(boxes)
    waiting = np.argsort(-np.asarray(scores), kind="stable")
    kept = []
    while len(waiting) > 0:
        best = waiting[0]
        others = waiting[1:]
        kept.append(best)
        overlap = iou_matrix(boxes[best], boxes[others])[0]
        same_class = labels[others] == labels[best]
        is_double = same_class & (overlap > iou_limit)
        waiting = others[~is_double]
    return np.array(kept, dtype=np.int64)


def sizes(boxes):
    """Size of each box in pixels: the side of a square with the same area."""
    return np.sqrt(_area(boxes))


def _as_boxes(boxes):
    """Any list of boxes as an array of shape (n, 4) with exact numbers."""
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)


def _area(boxes):
    """Width times height of each box."""
    boxes = _as_boxes(boxes)
    width = boxes[:, 2] - boxes[:, 0]
    height = boxes[:, 3] - boxes[:, 1]
    return width * height


def _shared_area(a, b):
    """Area that each box in a shares with each box in b. Shape (n, m)."""
    a = _as_boxes(a)[:, None, :]
    b = _as_boxes(b)[None, :, :]
    left = np.maximum(a[..., 0], b[..., 0])
    top = np.maximum(a[..., 1], b[..., 1])
    right = np.minimum(a[..., 2], b[..., 2])
    bottom = np.minimum(a[..., 3], b[..., 3])
    width = np.maximum(right - left, 0)
    height = np.maximum(bottom - top, 0)
    return width * height


def _divide_or_zero(top, bottom):
    """top / bottom, but 0 where bottom is 0."""
    bottom = np.broadcast_to(bottom, top.shape)
    result = np.zeros(top.shape)
    np.divide(top, bottom, out=result, where=bottom > 0)
    return result
