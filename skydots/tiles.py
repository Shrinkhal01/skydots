"""Cut a large photo into overlapping tiles, and join the detections of all tiles again."""

import numpy as np

from skydots.boxes import inside_share, iou_matrix, nms

JOIN_IOU = 0.5
JOIN_INSIDE = 0.6
TRUST_SCORE = 0.3


def make_tiles(width, height, size, overlap):
    """Square tiles (x, y, w, h) that cover the whole photo and never leave it."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")
    tile_width = min(size, width)
    tile_height = min(size, height)
    tiles = []
    for y in _starts(height, size, overlap):
        for x in _starts(width, size, overlap):
            tiles.append((x, y, tile_width, tile_height))
    return tiles


def merge(whole, from_tiles, iou_limit, inside_limit):
    """All boxes of the full photo, then the tile boxes that show something new."""
    clean = nms(from_tiles["boxes"], from_tiles["scores"], from_tiles["labels"], iou_limit)
    boxes = np.concatenate([whole["boxes"], from_tiles["boxes"][clean]])
    scores = np.concatenate([whole["scores"], from_tiles["scores"][clean]])
    labels = np.concatenate([whole["labels"], from_tiles["labels"][clean]])

    first_tile_box = len(whole["boxes"])
    kept = np.zeros(len(boxes), dtype=bool)
    kept[:first_tile_box] = True
    for i in range(first_tile_box, len(boxes)):
        rivals = boxes[kept & (labels == labels[i])]
        kept[i] = not _is_known(boxes[i], rivals, iou_limit, inside_limit)

    return {"boxes": boxes[kept], "scores": scores[kept], "labels": labels[kept]}


def join_simple(whole, from_tiles):
    """Rule "simple": put all boxes together and remove doubles by IoU only."""
    together = _together(whole, from_tiles)
    kept = nms(together["boxes"], together["scores"], together["labels"], JOIN_IOU)
    return _choose(together, kept)


def join_whole_first(whole, from_tiles):
    """Rule "whole_first": every box of the full photo stays, tiles only add new objects."""
    return merge(whole, from_tiles, JOIN_IOU, JOIN_INSIDE)


def join_trusted(whole, from_tiles):
    """Rule "trusted": only sure boxes of the full photo stay first. The rest competes by score."""
    is_sure = whole["scores"] >= TRUST_SCORE
    sure = _choose(whole, is_sure)
    unsure = _choose(whole, ~is_sure)
    return merge(sure, _together(unsure, from_tiles), JOIN_IOU, JOIN_INSIDE)


def _together(first, second):
    """Put two sets of detections into one."""
    return {key: np.concatenate([first[key], second[key]]) for key in ["boxes", "scores", "labels"]}


def _choose(found, wanted):
    """Keep only the wanted detections."""
    return {key: found[key][wanted] for key in ["boxes", "scores", "labels"]}


def _starts(length, size, overlap):
    """Where the tiles start along one side. The last tile ends exactly at the edge."""
    if length <= size:
        return [0]
    last = length - size
    step = size - overlap
    starts = list(range(0, last, step))
    starts.append(last)
    return starts


def _is_known(box, rivals, iou_limit, inside_limit):
    """True if one of the rival boxes already shows this object, or a part of it."""
    if len(rivals) == 0:
        return False
    overlap = iou_matrix(box, rivals)[0]
    box_in_rival = inside_share(box, rivals)[0]
    rival_in_box = inside_share(rivals, box)[:, 0]
    # Shared area / smaller area is the larger one of the two shares.
    share_of_smaller = np.maximum(box_in_rival, rival_in_box)
    return bool(overlap.max() > iou_limit or share_of_smaller.max() > inside_limit)


JOIN_RULES = {
    "simple": join_simple,
    "whole_first": join_whole_first,
    "trusted": join_trusted,
}
