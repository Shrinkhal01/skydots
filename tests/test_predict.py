"""Tests for one pass and slicing, with a detector that finds white squares."""

import numpy as np

from skydots.predict import one_pass, sliced


class WhiteDetector:
    """Finds all white pixels as one box, but only when the photo is small enough."""

    input_size = 100

    def __init__(self):
        self.seen_shapes = []

    def detect(self, image, score_limit):
        """Return one person around the white pixels."""
        self.seen_shapes.append(image.shape[:2])
        ys, xs = np.nonzero(image[:, :, 0])
        too_big = max(image.shape) > self.input_size
        if len(xs) == 0 or too_big:
            return make_found([])
        return make_found([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]])


def make_found(boxes):
    """Build a detections dict with score 0.9 and label 0."""
    count = len(boxes)
    return {
        "boxes": np.array(boxes, dtype=np.float32).reshape(count, 4),
        "scores": np.full(count, 0.9, dtype=np.float32),
        "labels": np.zeros(count, dtype=np.int64),
    }


def photo_with_square():
    """A black photo, 180 wide and 100 high, with a white square at (120, 30)."""
    photo = np.zeros((100, 180, 3), dtype=np.uint8)
    photo[30:40, 120:130] = 255
    return photo


def test_one_pass_looks_once_at_the_whole_photo():
    detector = WhiteDetector()
    found = one_pass(detector, photo_with_square(), 0.05)
    assert detector.seen_shapes == [(100, 180)]
    assert len(found["boxes"]) == 0


def test_sliced_moves_boxes_back_to_photo_pixels():
    detector = WhiteDetector()
    found, tile_count = sliced(detector, photo_with_square(), 0.05)
    assert tile_count == 2
    assert found["boxes"].tolist() == [[120, 30, 130, 40]]
    assert found["labels"].tolist() == [0]


def test_sliced_looks_at_the_whole_photo_and_at_unscaled_tiles():
    detector = WhiteDetector()
    sliced(detector, photo_with_square(), 0.05)
    assert detector.seen_shapes == [(100, 180), (100, 100), (100, 100)]


def test_zoom_2_cuts_tiles_of_half_the_size():
    detector = WhiteDetector()
    found, tile_count = sliced(detector, photo_with_square(), 0.05, zoom=2)
    # Tiles of 50 with overlap 10, so a step of 40. Across: 0, 40, 80, 120, 130. Down: 0, 40, 50.
    assert tile_count == 15
    assert detector.seen_shapes[1:] == [(50, 50)] * 15
    assert found["boxes"].tolist() == [[120, 30, 130, 40]]


def test_object_in_two_tiles_is_counted_once():
    photo = np.zeros((100, 180, 3), dtype=np.uint8)
    photo[30:40, 85:95] = 255
    found, _ = sliced(WhiteDetector(), photo, 0.05)
    assert found["boxes"].tolist() == [[85, 30, 95, 40]]


def test_nothing_found_gives_empty_arrays():
    photo = np.zeros((100, 180, 3), dtype=np.uint8)
    found, _ = sliced(WhiteDetector(), photo, 0.05)
    assert found["boxes"].shape == (0, 4)
