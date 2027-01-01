"""Checks our repair values against the official TIDE tool (needs: pip install tidecv).

Example: python3 scripts/05_check_with_tide.py --photos data/VisDrone2019-DET-val
"""

import argparse
import importlib
import sys
from pathlib import Path

from tidecv import TIDE, Data

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skydots.errors import REPAIRS, repair
from skydots.score import evaluate
from skydots.visdrone import load_truth

report = importlib.import_module("02_report")

SETTINGS_TO_CHECK = ["nano, one look, area", "nano, tiles, simple"]
NO_LIMIT = 1_000_000
ANY_CLASS = -1

# our name -> name in the TIDE tool
TIDE_NAMES = {"loose box": "Loc", "wrong class": "Cls", "double": "Dupe", "background": "Bkg", "not seen": "Miss"}


def corner_to_size(box):
    """(x1, y1, x2, y2) -> [x, y, width, height]"""
    x1, y1, x2, y2 = [float(value) for value in box]
    return [x1, y1, x2 - x1, y2 - y1]


def truths_for_tide(truths):
    """All objects and ignore boxes in the form of the TIDE tool."""
    data = Data("truth", max_dets=NO_LIMIT)
    for photo, truth in truths.items():
        for box, label in zip(truth["boxes"], truth["labels"]):
            data.add_ground_truth(photo, int(label), corner_to_size(box))
        for box in truth["ignore"]:
            data.add_ignore_region(photo, ANY_CLASS, corner_to_size(box))
    return data


def detections_for_tide(detections):
    """All detections in the form of the TIDE tool."""
    data = Data("found", max_dets=NO_LIMIT)
    for photo, found in detections.items():
        for box, score, label in zip(found["boxes"], found["scores"], found["labels"]):
            data.add_detection(photo, int(label), float(score), corner_to_size(box))
    return data


def our_repair_value(detections, truths, kind, ap50):
    """AP50 points won when this kind of error does not exist."""
    fixed_detections = {}
    fixed_truths = {}
    for photo in truths:
        fixed_detections[photo], fixed_truths[photo] = repair(detections[photo], truths[photo], kind)
    return 100 * (evaluate(fixed_detections, fixed_truths)["ap50"] - ap50)


def main():
    """Print our values next to the official ones."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", required=True)
    parser.add_argument("--raw", default="results/raw")
    arguments = parser.parse_args()
    truths = load_truth(arguments.photos)
    for name in SETTINGS_TO_CHECK:
        run_name, rule = report.SETTINGS[name]
        detections, _ = report.load_detections(Path(arguments.raw), run_name, rule)
        judge = TIDE(pos_threshold=0.5, background_threshold=0.1, mode=TIDE.BOX)
        run = judge.evaluate(truths_for_tide(truths), detections_for_tide(detections))
        official = {error.short_name: value for error, value in run.fix_main_errors().items()}

        ap50 = evaluate(detections, truths)["ap50"]
        print(f"CHECK {name}: AP50 ours {100 * ap50:.2f}, TIDE {run.ap:.2f}")
        for kind in REPAIRS:
            ours = our_repair_value(detections, truths, kind, ap50)
            print(f"  {kind:12s} ours {ours:+6.2f}   TIDE {official[TIDE_NAMES[kind]]:+6.2f}")


if __name__ == "__main__":
    main()
