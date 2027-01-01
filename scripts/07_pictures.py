"""Draws sheets of misses and false alarms, to look at the errors by eye.

The pictures stay on your computer (results/pictures is not in git), because they show people.
Example: python3 scripts/07_pictures.py --photos data/VisDrone2019-DET-val
"""

import argparse
import importlib
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skydots.boxes import sizes
from skydots.classes import CLASS_NAMES
from skydots.errors import MISS_REASONS, covered_share, sort_false_alarms, sort_misses
from skydots.visdrone import load_truth

report = importlib.import_module("02_report")

SETTING = "nano, tiles, simple"
COLUMNS, ROWS = 6, 4
CELL = 220          # pixels of one picture on the sheet
AROUND = 3.0        # show 3 times the object size
SMALLEST_VIEW = 48  # but at least 48 photo pixels
SURE_ALARM = 0.5
EASY_SIZE = 32
TEXT_HEIGHT = 22
GREEN, RED, WHITE, BLACK = (60, 220, 60), (60, 60, 255), (255, 255, 255), (0, 0, 0)


def cut_out(image, box):
    """A square part of the photo around the box, enlarged. Returns it with its corner and its scale."""
    x1, y1, x2, y2 = box
    side = int(max(AROUND * max(x2 - x1, y2 - y1), SMALLEST_VIEW))
    left = int((x1 + x2) / 2 - side / 2)
    top = int((y1 + y2) / 2 - side / 2)
    padded = cv2.copyMakeBorder(image, side, side, side, side, cv2.BORDER_CONSTANT, value=BLACK)
    part = padded[top + side:top + 2 * side, left + side:left + 2 * side]
    return cv2.resize(part, (CELL, CELL), interpolation=cv2.INTER_CUBIC), (left, top), CELL / side


def draw_box(cell, box, corner, scale, colour):
    """Draw one box of the photo on the cut-out."""
    x1, y1, x2, y2 = [int((value - corner[i % 2]) * scale) for i, value in enumerate(box)]
    cv2.rectangle(cell, (x1, y1), (x2, y2), colour, 1)


def add_text(cell, text):
    """Write one line under the picture."""
    line = np.zeros((TEXT_HEIGHT, CELL, 3), dtype=np.uint8)
    cv2.putText(line, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1, cv2.LINE_AA)
    return np.vstack([cell, line])


def draw_cell(folder, photo, main_box, green_boxes, red_boxes, text):
    """One picture of the sheet."""
    image = cv2.imread(str(Path(folder, "images", f"{photo}.jpg")))
    cell, corner, scale = cut_out(image, main_box)
    for box in green_boxes:
        draw_box(cell, box, corner, scale, GREEN)
    for box in red_boxes:
        draw_box(cell, box, corner, scale, RED)
    return add_text(cell, text)


def save_sheet(cells, path):
    """Put the cells into a grid and save it."""
    empty = np.zeros_like(cells[0])
    while len(cells) < COLUMNS * ROWS:
        cells.append(empty)
    rows = [np.hstack(cells[i:i + COLUMNS]) for i in range(0, COLUMNS * ROWS, COLUMNS)]
    cv2.imwrite(str(path), np.vstack(rows))
    print("saved", path)


def list_misses(detections, truths, reason):
    """All missed objects with this reason: (photo, object number)."""
    found = []
    for photo, truth in truths.items():
        for number in np.flatnonzero(sort_misses(detections[photo], truth) == reason):
            found.append((photo, number))
    return found


def list_easy_misses(detections, truths):
    """All missed objects that are large, not hidden and alone: (photo, object number)."""
    found = []
    for photo, truth in truths.items():
        large = sizes(truth["boxes"]) >= EASY_SIZE
        not_hidden = truth["occlusion"] == 0
        alone = covered_share(truth["boxes"]) == 0
        missed = sort_misses(detections[photo], truth) != "found"
        for number in np.flatnonzero(large & not_hidden & alone & missed):
            found.append((photo, number))
    return found


def list_background_alarms(detections, truths):
    """All sure false alarms where no object was marked: (photo, detection number)."""
    found = []
    for photo, truth in truths.items():
        kinds, _ = sort_false_alarms(detections[photo], truth)
        sure = detections[photo]["scores"] >= SURE_ALARM
        for number in np.flatnonzero((kinds == "background") & sure):
            found.append((photo, number))
    return found


def draw_some(items, rng):
    """A random choice that fits on one sheet."""
    count = min(len(items), COLUMNS * ROWS)
    chosen = rng.choice(len(items), count, replace=False)
    return [items[i] for i in chosen]


def main():
    """One sheet for each reason of a miss, and one for the sure false alarms on background."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", required=True)
    parser.add_argument("--raw", default="results/raw")
    arguments = parser.parse_args()
    out = Path("results/pictures")
    out.mkdir(parents=True, exist_ok=True)
    truths = load_truth(arguments.photos)
    run_name, rule = report.SETTINGS[SETTING]
    detections, _ = report.load_detections(Path(arguments.raw), run_name, rule)
    rng = np.random.default_rng(0)

    sheets = {reason: list_misses(detections, truths, reason) for reason in MISS_REASONS[1:]}
    sheets["easy"] = list_easy_misses(detections, truths)
    for reason, misses in sheets.items():
        cells = []
        for photo, number in draw_some(misses, rng):
            box = truths[photo]["boxes"][number]
            name = CLASS_NAMES[truths[photo]["labels"][number]]
            size = sizes(box)[0]
            near = [] if reason in ["not seen", "easy"] else detections[photo]["boxes"]
            cells.append(draw_cell(arguments.photos, photo, box, [box], near, f"{name}, {size:.0f} px"))
        save_sheet(cells, out / f"missed_{reason.replace(' ', '_')}.png")

    alarms = list_background_alarms(detections, truths)
    print(len(alarms), "sure false alarms on background")
    cells = []
    for photo, number in draw_some(alarms, rng):
        box = detections[photo]["boxes"][number]
        name = CLASS_NAMES[detections[photo]["labels"][number]]
        score = detections[photo]["scores"][number]
        text = f"said {name}, score {score:.2f}"
        cells.append(draw_cell(arguments.photos, photo, box, truths[photo]["boxes"], [box], text))
    save_sheet(cells, out / "false_alarms_on_background.png")


if __name__ == "__main__":
    main()
