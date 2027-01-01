"""Scores for a detector: average precision, recall by object size, confidence intervals.

"tp" (true positive) marks a detection that found an object.
"dropped" marks a detection inside an ignore box: it is neither right nor wrong.
"""

import numpy as np

from skydots.boxes import inside_share, iou_matrix, sizes
from skydots.classes import CLASS_NAMES

IOU_LIMITS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
RECALL_POINTS = np.linspace(0, 1, 101)
IGNORE_SHARE = 0.5

# Name, smallest size, first size that is too large. Size is sqrt(width * height) in pixels.
SIZE_BUCKETS = [
    ("<8", 0, 8),
    ("8-16", 8, 16),
    ("16-32", 16, 32),
    ("32-96", 32, 96),
    (">=96", 96, np.inf),
]


# ---------- one photo ----------

def match_photo(det, truth, iou_limit):
    """Give each detection, best score first, the best free object of its class."""
    iou = iou_matrix(det["boxes"], truth["boxes"])
    same_class = det["labels"][:, None] == truth["labels"][None, :]
    possible = same_class & (iou >= iou_limit)
    tp = np.zeros(len(det["boxes"]), dtype=bool)
    truth_found = np.zeros(len(truth["boxes"]), dtype=bool)

    for i in np.argsort(-det["scores"], kind="stable"):
        free = np.flatnonzero(possible[i] & ~truth_found)
        if len(free) == 0:
            continue
        free_iou = iou[i, free]
        equally_good = free[free_iou == free_iou.max()]
        best = equally_good[-1]  # the official COCO code also takes the last one
        tp[i] = True
        truth_found[best] = True

    ignored = inside_share(det["boxes"], truth["ignore"]) >= IGNORE_SHARE
    dropped = ~tp & ignored.any(axis=1)
    return {"tp": tp, "dropped": dropped, "truth_found": truth_found}


# ---------- average precision ----------

def average_precision(scores, tp, truth_count):
    """Average precision of one class, the COCO way. NaN if the class has no truth."""
    order = np.argsort(-scores, kind="stable")
    hits = tp[order].astype(np.int64)
    return _area_under_curve(hits, 1 - hits, truth_count)


def _area_under_curve(hits, misses, truth_count):
    """Mean precision at 101 recall points. Hits and misses are sorted, best score first."""
    if truth_count == 0:
        return np.nan
    hits_so_far = np.cumsum(hits)
    misses_so_far = np.cumsum(misses)
    recall = hits_so_far / truth_count
    precision = hits_so_far / np.maximum(hits_so_far + misses_so_far, 1)

    # Each precision becomes the largest precision found to its right.
    from_the_right = precision[::-1]
    precision = np.maximum.accumulate(from_the_right)[::-1]

    # The first place where each recall point is reached. Points never reached count as 0.
    places = np.searchsorted(recall, RECALL_POINTS, side="left")
    reached = places[places < len(precision)]
    return float(precision[reached].sum() / len(RECALL_POINTS))


# ---------- all photos ----------

def evaluate(dets, truths, recall_score_limit=0.3):
    """AP50, AP50:95, the same per class, and recall by object size."""
    dets, truths = _same_photos(dets, truths)
    ap = np.zeros((len(IOU_LIMITS), len(CLASS_NAMES)))
    for row, iou_limit in enumerate(IOU_LIMITS):
        tables = _match_all(dets, truths, iou_limit)
        for label, table in enumerate(tables):
            truth_count = table["truths_per_photo"].sum()
            ap[row, label] = average_precision(table["scores"], table["tp"], truth_count)

    per_class = {}
    for label, name in enumerate(CLASS_NAMES):
        per_class[name] = {
            "ap50": _number_or_none(ap[0, label]),
            "ap50_95": _number_or_none(ap[:, label].mean()),
            "truths": int(tables[label]["truths_per_photo"].sum()),
        }
    return {
        "ap50": _number_or_none(_mean_of_known(ap[0])),
        "ap50_95": _number_or_none(_mean_of_known(ap)),
        "per_class": per_class,
        "recall_by_size": _recall_by_size(dets, truths, recall_score_limit),
    }


def _same_photos(dets, truths):
    """Two lists in the same photo order. Dicts {photo name: ...} are matched by name."""
    if isinstance(dets, dict) and isinstance(truths, dict):
        if dets.keys() != truths.keys():
            raise ValueError("detections and truths do not have the same photo names")
        names = sorted(truths)
        dets = [dets[name] for name in names]
        truths = [truths[name] for name in names]
    if len(dets) != len(truths):
        raise ValueError("detections and truths do not have the same number of photos")
    return dets, truths


def _match_all(dets, truths, iou_limit):
    """Match each photo once. Returns one table per class, sorted by score."""
    photos, scores, labels, tps = [], [], [], []
    truths_per_photo = np.zeros((len(CLASS_NAMES), len(truths)), dtype=np.int64)
    for photo, (det, truth) in enumerate(zip(dets, truths)):
        match = match_photo(det, truth, iou_limit)
        counted = ~match["dropped"]
        photos.append(np.full(counted.sum(), photo))
        scores.append(det["scores"][counted])
        labels.append(det["labels"][counted])
        tps.append(match["tp"][counted])
        truths_per_photo[:, photo] = np.bincount(truth["labels"], minlength=len(CLASS_NAMES))

    photos = np.concatenate(photos)
    scores = np.concatenate(scores)
    labels = np.concatenate(labels)
    tps = np.concatenate(tps)
    best_first = np.argsort(-scores, kind="stable")

    tables = []
    for label in range(len(CLASS_NAMES)):
        rows = best_first[labels[best_first] == label]
        tables.append({
            "photo": photos[rows],
            "scores": scores[rows],
            "tp": tps[rows],
            "truths_per_photo": truths_per_photo[label],
        })
    return tables


def _mean_of_known(values):
    """Mean of all numbers that are not NaN. NaN if there is none."""
    known = values[~np.isnan(values)]
    if len(known) == 0:
        return np.nan
    return known.mean()


def _number_or_none(value):
    """A plain float, or None instead of NaN, because JSON has no NaN."""
    if np.isnan(value):
        return None
    return float(value)


# ---------- recall by size ----------

def _recall_by_size(dets, truths, score_limit):
    """Which part of the objects of each size was found, at IoU 0.5, all classes together."""
    object_sizes = [np.zeros(0)]
    found = [np.zeros(0, dtype=bool)]
    for det, truth in zip(dets, truths):
        match = match_photo(_above_score(det, score_limit), truth, 0.5)
        object_sizes.append(sizes(truth["boxes"]))
        found.append(match["truth_found"])
    object_sizes = np.concatenate(object_sizes)
    found = np.concatenate(found)

    result = {}
    for name, smallest, too_large in SIZE_BUCKETS:
        in_bucket = (object_sizes >= smallest) & (object_sizes < too_large)
        truth_count = int(in_bucket.sum())
        found_count = int(found[in_bucket].sum())
        recall = found_count / truth_count if truth_count > 0 else None
        result[name] = {"truths": truth_count, "found": found_count, "recall": recall}
    return result


def _above_score(det, score_limit):
    """Only the detections with at least this score."""
    good = det["scores"] >= score_limit
    return {
        "boxes": det["boxes"][good],
        "scores": det["scores"][good],
        "labels": det["labels"][good],
    }


# ---------- confidence intervals ----------

def bootstrap_ci(dets, truths, iou_limit=0.5, rounds=1000, seed=0):
    """Mean AP with its 95% interval: how much would it change with other photos?"""
    dets, truths = _same_photos(dets, truths)
    tables = _match_all(dets, truths, iou_limit)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(rounds):
        repeats = _draw_photos(rng, len(truths))
        values.append(_mean_ap(tables, repeats))

    each_photo_once = np.ones(len(truths), dtype=np.int64)
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return {
        "value": float(_mean_ap(tables, each_photo_once)),
        "low": float(low),
        "high": float(high),
    }


def paired_bootstrap(dets_a, dets_b, truths, iou_limit=0.5, rounds=1000, seed=0, truths_b=None):
    """Mean AP of b minus mean AP of a, with its 95% interval, on the same drawn photos."""
    if truths_b is None:
        truths_b = truths
    dets_a, truths_a = _same_photos(dets_a, truths)
    dets_b, truths_b = _same_photos(dets_b, truths_b)
    tables_a = _match_all(dets_a, truths_a, iou_limit)
    tables_b = _match_all(dets_b, truths_b, iou_limit)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(rounds):
        repeats = _draw_photos(rng, len(truths))
        differences.append(_mean_ap(tables_b, repeats) - _mean_ap(tables_a, repeats))

    each_photo_once = np.ones(len(truths), dtype=np.int64)
    difference = _mean_ap(tables_b, each_photo_once) - _mean_ap(tables_a, each_photo_once)
    low, high = np.nanpercentile(differences, [2.5, 97.5])
    return {"difference": float(difference), "low": float(low), "high": float(high)}


def bootstrap_mean(values, photo, photo_count, rounds=1000, seed=0):
    """Mean of one value per object, with its 95% interval. Draws photos, not objects."""
    if len(values) == 0:
        return {"value": None, "low": None, "high": None}
    values = np.asarray(values, dtype=np.float64)
    sum_per_photo = np.bincount(photo, weights=values, minlength=photo_count)
    objects_per_photo = np.bincount(photo, minlength=photo_count)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(rounds):
        repeats = _draw_photos(rng, photo_count)
        object_count = (repeats * objects_per_photo).sum()
        if object_count > 0:
            means.append((repeats * sum_per_photo).sum() / object_count)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"value": float(values.mean()), "low": float(low), "high": float(high)}


def _draw_photos(rng, photo_count):
    """Draw as many photos as there are, with repeats. Returns how often each one was drawn."""
    drawn = rng.integers(0, photo_count, photo_count)
    return np.bincount(drawn, minlength=photo_count)


def _mean_ap(tables, repeats):
    """Mean AP over the classes when each photo appears as often as repeats says."""
    values = []
    for table in tables:
        # A detection counts as often as its photo was drawn. Sorting again is not needed.
        times = repeats[table["photo"]]
        hits = times * table["tp"]
        misses = times - hits
        truth_count = (repeats * table["truths_per_photo"]).sum()
        values.append(_area_under_curve(hits, misses, truth_count))
    return _mean_of_known(np.array(values))
