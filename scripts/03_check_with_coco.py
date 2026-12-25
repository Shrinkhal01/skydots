"""Checks our AP50 against the official COCO tool on the real data (needs: pip install pycocotools).

COCO "crowd" boxes work like our ignore boxes at IoU 0.5: a detection that lies half inside is not counted.
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skydots.classes import CLASS_NAMES
from skydots.score import evaluate
from skydots.visdrone import load_truth

report = importlib.import_module("02_report")


def annotation(number, photo, label, box, is_crowd):
    """One object in COCO form."""
    x1, y1, x2, y2 = [float(value) for value in box]
    width, height = x2 - x1, y2 - y1
    return {
        "id": number, "image_id": photo, "category_id": label, "bbox": [x1, y1, width, height],
        "area": width * height, "iscrowd": int(is_crowd),
    }


def truths_as_coco(truths):
    """All truths in COCO form. Ignore boxes become crowd boxes of every class."""
    annotations = []
    for photo, truth in enumerate(truths.values()):
        for box, label in zip(truth["boxes"], truth["labels"]):
            annotations.append(annotation(len(annotations) + 1, photo, int(label), box, False))
        for box in truth["ignore"]:
            for label in range(len(CLASS_NAMES)):
                annotations.append(annotation(len(annotations) + 1, photo, label, box, True))
    coco = COCO()
    coco.dataset = {
        "info": {}, "images": [{"id": n} for n in range(len(truths))], "annotations": annotations,
        "categories": [{"id": n, "name": name} for n, name in enumerate(CLASS_NAMES)],
    }
    coco.createIndex()
    return coco


def coco_ap50(coco, truths, detections):
    """AP50 from the official tool."""
    rows = []
    for photo, name in enumerate(truths):
        found = detections[name]
        for box, score, label in zip(found["boxes"], found["scores"], found["labels"]):
            x1, y1, x2, y2 = [float(value) for value in box]
            rows.append([photo, x1, y1, x2 - x1, y2 - y1, float(score), int(label)])
    judge = COCOeval(coco, coco.loadRes(np.array(rows)), "bbox")
    judge.params.iouThrs = np.array([0.5])
    judge.params.maxDets = [100000]
    judge.params.areaRng = [[0, 1e10]]
    judge.params.areaRngLbl = ["all"]
    judge.evaluate()
    judge.accumulate()
    return float(judge.eval["precision"][0, :, :, 0, 0].mean())


def main():
    """Compare both tools for three settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", required=True)
    parser.add_argument("--raw", default="results/raw")
    arguments = parser.parse_args()
    truths = load_truth(arguments.photos)
    coco = truths_as_coco(truths)
    for name in ["nano, one look, linear", "nano, tiles, simple", "s, tiles, simple"]:
        run_name, rule = report.SETTINGS[name]
        detections, _ = report.load_detections(Path(arguments.raw), run_name, rule)
        ours = evaluate(detections, truths)["ap50"]
        official = coco_ap50(coco, truths, detections)
        print(f"CHECK {name}: ours {ours:.5f}, COCO tool {official:.5f}")


if __name__ == "__main__":
    main()
