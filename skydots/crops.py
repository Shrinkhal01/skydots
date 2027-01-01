"""Cuts training pictures out of a photo. Each one looks like a picture that the detector gets later.

Zoom 0 means the whole photo, 1 a tile, 2 a tile of half the size that is enlarged 2 times.
"""

import cv2
import numpy as np

from skydots.boxes import inside_share, sizes
from skydots.detector import GRAY, letterbox

# The five pictures that are made from one photo.
LOOKS = {
    "tiles": [0, 1, 1, 1, 1],
    "zoom": [0, 1, 1, 2, 2],
}

SMALLEST_TILE = 0.8  # the size of a tile changes a little each time
LARGEST_TILE = 1.25
MIN_VISIBLE = 0.5    # an object counts when at least half of its box is in the picture
MIN_SIZE = 4         # smaller objects, as the network sees them, cannot be learned


def make_crops(image, truth, size, looks, rare_first, rng):
    """Make one picture for each look. Returns a list of (picture, boxes, labels)."""
    image = hide_ignored(image, truth)
    boxes = truth["boxes"]
    labels = truth["labels"]
    if rng.random() < 0.5:
        image, boxes = flip(image, boxes)
    height, width = image.shape[:2]
    crops = []
    for zoom in looks:
        if zoom == 0:
            window = (0, 0, width, height)
        else:
            side = int(size / zoom * rng.uniform(SMALLEST_TILE, LARGEST_TILE))
            target = choose_target(boxes, labels, width, height, rare_first, rng)
            window = choose_window(width, height, side, target, rng)
        canvas, new_boxes, new_labels = cut(image, boxes, labels, window, size)
        crops.append((change_colours(canvas, rng), new_boxes, new_labels))
    return crops


def hide_ignored(image, truth):
    """Paint the ignore boxes gray, but keep the real objects in them visible."""
    painted = image.copy()
    for x1, y1, x2, y2 in truth["ignore"].astype(int):
        painted[y1:y2, x1:x2] = GRAY
    for x1, y1, x2, y2 in truth["boxes"].astype(int):
        painted[y1:y2, x1:x2] = image[y1:y2, x1:x2]
    return painted


def flip(image, boxes):
    """Mirror left and right."""
    width = image.shape[1]
    mirrored = boxes.copy()
    mirrored[:, 0] = width - boxes[:, 2]
    mirrored[:, 2] = width - boxes[:, 0]
    return image[:, ::-1].copy(), mirrored


def choose_target(boxes, labels, width, height, rare_first, rng):
    """The box of one object, or a random point if the photo has no objects."""
    if len(labels) == 0:
        x = rng.uniform(0, width)
        y = rng.uniform(0, height)
        return [x, y, x, y]
    return boxes[choose_object(labels, rare_first, rng)]


def choose_object(labels, rare_first, rng):
    """Number of a random object. Rare first: choose a class, then one object of this class."""
    if not rare_first:
        return rng.integers(len(labels))
    label = rng.choice(np.unique(labels))
    return rng.choice(np.flatnonzero(labels == label))


def choose_window(width, height, side, box, rng):
    """A square window (x, y, w, h) inside the photo, with the centre of the box somewhere in it."""
    x1, y1, x2, y2 = box
    x = choose_start((x1 + x2) / 2, side, width, rng)
    y = choose_start((y1 + y2) / 2, side, height, rng)
    return x, y, min(side, width), min(side, height)


def choose_start(centre, side, photo_side, rng):
    """Where the window starts in one direction."""
    largest_start = max(0, photo_side - side)
    start = centre - rng.uniform(0, side)
    return int(np.clip(round(start), 0, largest_start))


def cut(image, boxes, labels, window, size):
    """Cut the window out, bring it to the network size, and move the boxes with it."""
    x, y, width, height = window
    part = image[y:y + height, x:x + width]
    is_larger = max(width, height) > size
    canvas, ratio = letterbox(part, size, cv2.INTER_AREA if is_larger else cv2.INTER_LINEAR)
    if len(labels) == 0:
        return canvas, boxes, labels

    visible = inside_share(boxes, np.array([[x, y, x + width, y + height]]))[:, 0]
    moved = boxes - np.array([x, y, x, y], dtype=np.float32)
    moved[:, [0, 2]] = moved[:, [0, 2]].clip(0, width)
    moved[:, [1, 3]] = moved[:, [1, 3]].clip(0, height)
    moved = (moved * ratio).astype(np.float32)
    good = (visible >= MIN_VISIBLE) & (sizes(moved) >= MIN_SIZE)
    return canvas, moved[good], labels[good]


def change_colours(canvas, rng):
    """Change hue, saturation and brightness a little, because light is never the same."""
    change = rng.uniform(-1, 1, 3) * np.array([5, 30, 30])
    hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + int(change[0])) % 180
    hsv[..., 1] = (hsv[..., 1] + int(change[1])).clip(0, 255)
    hsv[..., 2] = (hsv[..., 2] + int(change[2])).clip(0, 255)
    changed = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    is_gray = (canvas == GRAY).all(axis=2)
    changed[is_gray] = GRAY  # the detector always fills with exactly this gray
    return changed


def to_targets(boxes, labels, rows):
    """The form that YOLOX wants: (label, centre x, centre y, width, height), filled with empty rows."""
    targets = np.zeros((rows, 5), dtype=np.float32)
    count = len(labels)
    targets[:count, 0] = labels
    targets[:count, 1:3] = (boxes[:, 0:2] + boxes[:, 2:4]) / 2
    targets[:count, 3:5] = boxes[:, 2:4] - boxes[:, 0:2]
    return targets
