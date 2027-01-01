"""Why does the detector fail? Gives every missed object and every false alarm one cause.

The kinds of false alarms follow TIDE (Bolya et al., 2020), written by hand here.
"Touches" means IoU 0.1 or more, "fits" means IoU 0.5 or more.
"""

import numpy as np

from skydots.boxes import inside_share, iou_matrix, sizes
from skydots.score import match_photo

SURE_SCORE = 0.3
TOUCHES = 0.1
FITS = 0.5

MISS_REASONS = ["found", "unsure", "wrong class", "loose box", "shared box", "not seen"]
REPAIRS = ["loose box", "wrong class", "double", "background", "not seen"]


# ---------- one object: why was it missed? ----------

def sort_misses(det, truth, sure_score=SURE_SCORE):
    """One reason for each object of a photo. The first reason that fits is taken."""
    match = match_photo(det, truth, FITS)
    found_at_any_score = match["truth_found"]
    found_and_sure = match_photo(_sure_only(det, sure_score), truth, FITS)["truth_found"]

    iou = iou_matrix(truth["boxes"], det["boxes"])
    same_class = truth["labels"][:, None] == det["labels"][None, :]
    # A box that already found another object does not explain this miss.
    is_free = ~match["tp"][None, :]

    wrong_class = (is_free & ~same_class & (iou >= FITS)).any(axis=1)
    loose_box = (is_free & same_class & (iou >= TOUCHES)).any(axis=1)
    shared_box = (~is_free & same_class & (iou >= FITS)).any(axis=1)

    # Written from the last reason to the first, so the first one wins.
    reasons = np.full(len(truth["boxes"]), "not seen", dtype=object)
    reasons[shared_box] = "shared box"
    reasons[loose_box] = "loose box"
    reasons[wrong_class] = "wrong class"
    reasons[found_at_any_score] = "unsure"
    reasons[found_and_sure] = "found"
    return reasons


def wrong_names(det, truth):
    """The wrong label each object got, if that is why it was missed. Otherwise -1."""
    reasons = sort_misses(det, truth)
    is_free = ~match_photo(det, truth, FITS)["tp"]
    iou = iou_matrix(truth["boxes"], det["boxes"])
    names = np.full(len(reasons), -1)
    for i in np.flatnonzero(reasons == "wrong class"):
        other_name = det["labels"] != truth["labels"][i]
        rivals = np.flatnonzero(is_free & other_name & (iou[i] >= FITS))
        best = rivals[np.argmax(det["scores"][rivals])]
        names[i] = det["labels"][best]
    return names


def list_objects(dets, truths):
    """One table with all objects of all photos: photo number, label, size, crowd, hidden mark, reason."""
    columns = {"photo": [], "label": [], "size": [], "covered": [], "hidden": [], "reason": []}
    for number, name in enumerate(sorted(truths)):
        truth = truths[name]
        columns["photo"].append(np.full(len(truth["boxes"]), number))
        columns["label"].append(truth["labels"])
        columns["size"].append(sizes(truth["boxes"]))
        columns["covered"].append(covered_share(truth["boxes"]))
        columns["hidden"].append(truth["occlusion"])
        columns["reason"].append(sort_misses(dets[name], truth))
    return {key: np.concatenate(parts) for key, parts in columns.items()}


# ---------- one detection: what is wrong with it? ----------

def sort_false_alarms(det, truth):
    """The kind of each detection, and the number of the object it was meant for (-1 = none)."""
    count = len(det["boxes"])
    match = match_photo(det, truth, FITS)
    kinds = np.full(count, "both wrong", dtype=object)
    targets = np.full(count, -1)

    iou = iou_matrix(det["boxes"], truth["boxes"])
    same_class = det["labels"][:, None] == truth["labels"][None, :]
    for i in range(count):
        if match["tp"][i]:
            kinds[i] = "right"
            continue
        if match["dropped"][i]:
            kinds[i] = "dropped"
            continue
        own_iou, own_target = _best(iou[i] * same_class[i])
        other_iou, other_target = _best(iou[i] * ~same_class[i])
        if TOUCHES <= own_iou < FITS:
            kinds[i] = "loose box"
            targets[i] = own_target
        elif other_iou >= FITS:
            kinds[i] = "wrong class"
            targets[i] = other_target
        elif own_iou >= FITS:
            kinds[i] = "double"
        elif max(own_iou, other_iou) < TOUCHES:
            kinds[i] = "background"
    return kinds, targets


# ---------- what if one kind of error did not exist? ----------

def repair(det, truth, kind):
    """Return detections and truth of a photo as if this kind of error did not exist."""
    kinds, targets = sort_false_alarms(det, truth)
    if kind == "not seen":
        return det, _without_unseen(det, truth, targets)

    boxes = det["boxes"].copy()
    labels = det["labels"].copy()
    keep = kinds != kind
    if kind in ["loose box", "wrong class"]:
        already_found = match_photo(det, truth, FITS)["truth_found"].copy()
        for i in np.argsort(-det["scores"], kind="stable"):
            if kinds[i] != kind or already_found[targets[i]]:
                continue
            already_found[targets[i]] = True
            keep[i] = True
            labels[i] = truth["labels"][targets[i]]
            if kind == "loose box":
                boxes[i] = truth["boxes"][targets[i]]
    fixed = {"boxes": boxes[keep], "scores": det["scores"][keep], "labels": labels[keep]}
    return fixed, truth


def _without_unseen(det, truth, targets):
    """Only the objects that were found, or that a better box or name would have found."""
    reachable = match_photo(det, truth, FITS)["truth_found"].copy()
    reachable[targets[targets >= 0]] = True
    return {
        "boxes": truth["boxes"][reachable],
        "labels": truth["labels"][reachable],
        "ignore": truth["ignore"],
    }


# ---------- crowds ----------

def covered_share(boxes):
    """Largest part of each box that lies under one other box. 0 means it stands alone."""
    share = inside_share(boxes, boxes)
    if len(share) == 0:
        return np.zeros(0)
    np.fill_diagonal(share, 0)
    return share.max(axis=1)


# ---------- helpers ----------

def _sure_only(det, sure_score):
    """Only the detections with at least this score."""
    sure = det["scores"] >= sure_score
    return {key: det[key][sure] for key in ["boxes", "scores", "labels"]}


def _best(values):
    """The largest value and its place. 0 and -1 if there is none."""
    if len(values) == 0:
        return 0.0, -1
    place = int(np.argmax(values))
    return float(values[place]), place
