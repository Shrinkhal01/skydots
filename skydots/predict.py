"""Two ways to look at a photo: once as a whole, or also in tiles."""

import numpy as np

from skydots.tiles import JOIN_RULES, make_tiles


def one_pass(detector, image, score_limit):
    """Run the detector once on the whole photo."""
    return detector.detect(image, score_limit)


def sliced(detector, image, score_limit, overlap_share=0.2, rule="simple", zoom=1):
    """Find objects in the whole photo and in tiles, and join them. Return them and the number of tiles."""
    whole, from_tiles, tile_count = look_twice(detector, image, score_limit, overlap_share, zoom)
    found = JOIN_RULES[rule](whole, from_tiles)
    return found, tile_count


def look_twice(detector, image, score_limit, overlap_share=0.2, zoom=1):
    """Run the detector on the whole photo and on tiles, and keep the two results apart.

    Zoom 2 cuts tiles of half the size. The detector enlarges them, so every object looks 2 times larger.
    """
    height, width = image.shape[:2]
    size = detector.input_size // zoom
    overlap = int(size * overlap_share)
    tiles = make_tiles(width, height, size, overlap)

    whole = detector.detect(image, score_limit)
    parts = []
    for tile in tiles:
        parts.append(detect_in_tile(detector, image, tile, score_limit))

    from_tiles = join(parts)
    return whole, from_tiles, len(tiles)


def detect_in_tile(detector, image, tile, score_limit):
    """Run the detector on one tile and move its boxes to their place in the photo."""
    x, y, width, height = tile
    crop = image[y:y + height, x:x + width]
    found = detector.detect(crop, score_limit)
    shift = np.array([x, y, x, y], dtype=np.float32)
    return {
        "boxes": found["boxes"] + shift,
        "scores": found["scores"],
        "labels": found["labels"],
    }


def join(parts):
    """Put the detections of several tiles into one dict."""
    return {
        "boxes": np.concatenate([part["boxes"] for part in parts]),
        "scores": np.concatenate([part["scores"] for part in parts]),
        "labels": np.concatenate([part["labels"] for part in parts]),
    }
