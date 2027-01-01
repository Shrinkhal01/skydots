"""Reads the VisDrone photos and their annotation files."""

from pathlib import Path

import numpy as np

from skydots.classes import FROM_VISDRONE


def photo_paths(folder):
    """Return the paths of all photos in folder/images, sorted by name."""
    return sorted(Path(folder, "images").glob("*.jpg"))


def without_places_of(names, other_names):
    """Leave out photos of a place that appears in the other list, too.

    The first 7 digits of a VisDrone name are the place: 0000072_00137_d_0000002 shows place 0000072.
    24 places appear both in training and in validation. Training on them would be cheating.
    """
    known_places = {name[:7] for name in other_names}
    return [name for name in names if name[:7] not in known_places]


def load_truth(folder):
    """Read all files in folder/annotations into {photo name: truth}."""
    truths = {}
    for path in sorted(Path(folder, "annotations").glob("*.txt")):
        truths[path.stem] = read_annotation(path)
    return truths


def read_annotation(path):
    """Read one annotation file into a truth dict."""
    boxes = []
    labels = []
    occlusion = []
    ignore = []
    for line in Path(path).read_text().splitlines():
        if line.strip() == "":
            continue
        box, score, category, hidden = read_line(line)
        if not has_area(box):
            continue
        if score == 0 or category not in FROM_VISDRONE:
            ignore.append(box)
        else:
            boxes.append(box)
            labels.append(FROM_VISDRONE[category])
            occlusion.append(hidden)
    return {
        "boxes": to_box_array(boxes),
        "labels": np.array(labels, dtype=np.int64),
        "occlusion": np.array(occlusion, dtype=np.int64),
        "ignore": to_box_array(ignore),
    }


def read_line(line):
    """Turn "x,y,w,h,score,category,cut,hidden" into a corner box, score, category and hidden mark.

    The hidden mark is 0 (nothing hidden), 1 (up to half) or 2 (more than half).
    """
    values = line.split(",")
    x, y, width, height, score, category, _, hidden = [int(value) for value in values[:8]]
    box = [x, y, x + width, y + height]
    return box, score, category, hidden


def has_area(box):
    """Tell whether a box is wider and higher than zero."""
    x1, y1, x2, y2 = box
    return x2 > x1 and y2 > y1


def to_box_array(boxes):
    """Make a float array of shape (n, 4), also when there are no boxes."""
    return np.array(boxes, dtype=np.float32).reshape(-1, 4)
