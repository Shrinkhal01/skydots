"""Tests for the training pictures. Every example is small enough to check on paper."""

import numpy as np

from skydots.crops import (
    LOOKS,
    change_colours,
    choose_object,
    choose_window,
    cut,
    flip,
    hide_ignored,
    make_crops,
    to_targets,
)

GRAY = 114
CAR, BUS = 2, 4


def rng():
    """The same random numbers in every test."""
    return np.random.default_rng(0)


def truth(boxes, labels, ignore=()):
    """The truth of one photo."""
    return {
        "boxes": np.array(boxes, dtype=np.float32).reshape(-1, 4),
        "labels": np.array(labels, dtype=np.int64),
        "ignore": np.array(ignore, dtype=np.float32).reshape(-1, 4),
    }


# ---------- ignore boxes ----------

def test_ignore_boxes_become_gray():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    hidden = hide_ignored(image, truth([], [], ignore=[(5, 5, 10, 10)]))
    assert (hidden[5:10, 5:10] == GRAY).all()
    assert hidden.sum() == 25 * 3 * GRAY
    assert image.sum() == 0  # the input stays as it was


def test_an_object_inside_an_ignore_box_stays_visible():
    image = np.full((20, 20, 3), 7, dtype=np.uint8)
    hidden = hide_ignored(image, truth([(6, 6, 8, 8)], [CAR], ignore=[(5, 5, 10, 10)]))
    assert (hidden[6:8, 6:8] == 7).all()
    assert (hidden[9, 9] == GRAY).all()


# ---------- mirror ----------

def test_flip_mirrors_photo_and_boxes():
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    image[0, 0] = 255
    mirrored, boxes = flip(image, np.array([[2, 1, 5, 4]], dtype=np.float32))
    assert mirrored[0, 19, 0] == 255
    assert boxes.tolist() == [[15, 1, 18, 4]]


# ---------- where to cut ----------

def test_the_window_holds_the_centre_of_the_object():
    generator = rng()
    for _ in range(200):
        x, y, width, height = choose_window(1000, 800, 100, [480, 300, 520, 340], generator)
        assert (width, height) == (100, 100)
        assert x <= 500 <= x + width
        assert y <= 320 <= y + height


def test_the_window_stays_inside_the_photo():
    generator = rng()
    for _ in range(200):
        x, y, width, height = choose_window(1000, 800, 100, [990, 0, 1000, 10], generator)
        assert x >= 0 and y >= 0
        assert x + width <= 1000 and y + height <= 800


def test_a_small_photo_is_used_as_a_whole():
    assert choose_window(80, 60, 100, [10, 10, 20, 20], rng()) == (0, 0, 80, 60)


def test_rare_first_chooses_the_class_before_the_object():
    labels = np.array([CAR] * 99 + [BUS])
    generator = rng()
    plain = [labels[choose_object(labels, False, generator)] for _ in range(1000)]
    rare = [labels[choose_object(labels, True, generator)] for _ in range(1000)]
    assert plain.count(BUS) < 40    # 1 of 100 objects
    assert rare.count(BUS) > 400    # 1 of 2 classes


# ---------- cutting ----------

def test_cut_moves_and_enlarges_the_boxes():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = np.array([[20, 30, 30, 40]], dtype=np.float32)
    canvas, new_boxes, labels = cut(image, boxes, np.array([CAR]), (10, 20, 50, 50), 100)
    # The window of 50 becomes 100, so everything is 2 times larger: (20 - 10) * 2 = 20, (30 - 20) * 2 = 20.
    assert canvas.shape == (100, 100, 3)
    assert new_boxes.tolist() == [[20, 20, 40, 40]]
    assert labels.tolist() == [CAR]


def test_cut_drops_objects_that_are_mostly_outside():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = np.array([[44, 0, 54, 10], [46, 20, 56, 30]], dtype=np.float32)
    # The window ends at x = 50. First box: 6 of 10 pixels inside. Second box: 4 of 10 pixels inside.
    _, new_boxes, labels = cut(image, boxes, np.array([CAR, BUS]), (0, 0, 50, 50), 50)
    assert new_boxes.tolist() == [[44, 0, 50, 10]]
    assert labels.tolist() == [CAR]


def test_cut_drops_objects_that_the_network_cannot_see():
    image = np.zeros((400, 400, 3), dtype=np.uint8)
    boxes = np.array([[0, 0, 12, 12], [0, 50, 20, 70]], dtype=np.float32)
    # 400 pixels become 100. 12 pixels become 3 (too small), 20 pixels become 5.
    _, new_boxes, _ = cut(image, boxes, np.array([CAR, CAR]), (0, 0, 400, 400), 100)
    assert new_boxes.tolist() == [[0, 12.5, 5, 17.5]]


# ---------- colours ----------

def test_gray_stays_gray_when_the_colours_change():
    canvas = np.full((10, 10, 3), GRAY, dtype=np.uint8)
    canvas[:5] = (200, 50, 50)
    changed = change_colours(canvas, rng())
    assert (changed[5:] == GRAY).all()  # the detector always fills with exactly this gray
    assert (changed[:5] != canvas[:5]).any()


# ---------- everything together ----------

def test_make_crops_gives_one_picture_for_each_look():
    image = np.zeros((300, 500, 3), dtype=np.uint8)
    scene = truth([(100, 100, 140, 140)], [CAR])
    for looks in LOOKS.values():
        crops = make_crops(image, scene, 64, looks, False, rng())
        assert len(crops) == 5
        assert all(canvas.shape == (64, 64, 3) for canvas, _, _ in crops)


def test_make_crops_works_without_objects():
    image = np.zeros((300, 500, 3), dtype=np.uint8)
    crops = make_crops(image, truth([], []), 64, LOOKS["zoom"], True, rng())
    assert [len(labels) for _, _, labels in crops] == [0, 0, 0, 0, 0]


def test_targets_are_class_centre_and_size_with_empty_rows_at_the_end():
    targets = to_targets(np.array([[10, 20, 30, 60]], dtype=np.float32), np.array([BUS]), 3)
    assert targets.tolist() == [[BUS, 20, 40, 20, 40], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]
