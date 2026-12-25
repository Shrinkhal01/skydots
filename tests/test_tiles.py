import numpy as np
import pytest

from skydots.tiles import make_tiles, merge


def detections(rows):
    """Rows of (x1, y1, x2, y2, score, label) as one detection dict."""
    table = np.array(rows, dtype=np.float32).reshape(-1, 6)
    return {
        "boxes": table[:, :4],
        "scores": table[:, 4],
        "labels": table[:, 5].astype(np.int64),
    }


def test_tiles_of_a_small_example():
    # step 6: starts at 0, then the last tile ends at the edge, 15 - 10 = 5
    assert make_tiles(15, 10, 10, 4) == [(0, 0, 10, 10), (5, 0, 10, 10)]


def test_no_double_tile_when_the_size_fits_exactly():
    assert make_tiles(16, 10, 10, 4) == [(0, 0, 10, 10), (6, 0, 10, 10)]


def test_small_photo_is_one_tile():
    assert make_tiles(300, 200, 416, 100) == [(0, 0, 300, 200)]


def test_photo_that_is_small_in_one_direction():
    assert make_tiles(600, 200, 416, 100) == [(0, 0, 416, 200), (184, 0, 416, 200)]


@pytest.mark.parametrize("width,height", [(1360, 765), (1916, 1078), (960, 540), (417, 416)])
@pytest.mark.parametrize("overlap", [0, 83, 200])
def test_every_pixel_is_covered_and_no_tile_leaves_the_photo(width, height, overlap):
    seen = np.zeros((height, width), dtype=int)
    tiles = make_tiles(width, height, 416, overlap)
    for x, y, w, h in tiles:
        assert (w, h) == (416, 416)
        assert x >= 0 and y >= 0
        assert x + w <= width and y + h <= height
        seen[y:y + h, x:x + w] += 1
    assert seen.min() >= 1
    assert len(tiles) == len(set(tiles))


def test_neighbours_overlap_at_least_as_much_as_asked():
    starts = [x for x, y, w, h in make_tiles(1360, 416, 416, 100)]
    steps = np.diff(starts)
    assert steps.max() <= 316


def test_overlap_must_be_smaller_than_the_tile():
    with pytest.raises(ValueError):
        make_tiles(1000, 1000, 416, 416)


def test_table_seen_in_two_tiles_stays_one_object():
    # Real bug: the two halves have IoU 232 / 600 = 0.39 with each other, so NMS alone keeps both.
    whole = detections([[0, 0, 600, 400, 0.6, 0]])
    halves = detections([[0, 0, 416, 400, 0.9, 0], [184, 0, 600, 400, 0.8, 0]])
    result = merge(whole, halves, 0.5, 0.7)
    assert result["boxes"].tolist() == [[0, 0, 600, 400]]


def test_table_stays_one_object_when_only_the_inside_rule_can_see_it():
    # IoU of a half with the whole is 416 / 600 = 0.69, below this IoU limit of 0.75
    whole = detections([[0, 0, 600, 400, 0.6, 0]])
    halves = detections([[0, 0, 416, 400, 0.9, 0], [184, 0, 600, 400, 0.8, 0]])
    result = merge(whole, halves, 0.75, 0.7)
    assert len(result["boxes"]) == 1


def test_small_piece_of_a_large_object_is_not_added():
    whole = detections([[0, 0, 600, 400, 0.6, 0]])
    piece = detections([[0, 0, 100, 100, 0.9, 0]])
    assert len(merge(whole, piece, 0.5, 0.7)["boxes"]) == 1


def test_large_tile_box_around_a_kept_small_box_is_not_added():
    whole = detections([[10, 10, 20, 20, 0.6, 0]])
    around = detections([[0, 0, 100, 100, 0.9, 0]])
    assert len(merge(whole, around, 0.5, 0.7)["boxes"]) == 1


def test_new_object_from_a_tile_is_added():
    whole = detections([[0, 0, 600, 400, 0.6, 0]])
    new = detections([[700, 0, 710, 10, 0.4, 0]])
    result = merge(whole, new, 0.5, 0.7)
    assert result["boxes"].tolist() == [[0, 0, 600, 400], [700, 0, 710, 10]]
    assert result["scores"] == pytest.approx([0.6, 0.4])


def test_another_class_inside_a_large_box_is_added():
    whole = detections([[0, 0, 600, 400, 0.6, 4]])
    person = detections([[10, 10, 20, 30, 0.4, 0]])
    assert merge(whole, person, 0.5, 0.7)["labels"].tolist() == [4, 0]


def test_all_boxes_of_the_whole_photo_are_kept():
    whole = detections([[0, 0, 10, 10, 0.6, 0], [0, 0, 10, 10, 0.5, 0]])
    assert len(merge(whole, detections([]), 0.5, 0.7)["boxes"]) == 2


def test_object_seen_twice_in_the_overlap_is_added_once():
    twice = detections([[0, 0, 10, 10, 0.6, 0], [1, 0, 11, 10, 0.8, 0]])
    result = merge(detections([]), twice, 0.5, 0.7)
    assert result["scores"] == pytest.approx([0.8])


def test_tile_boxes_are_compared_with_tile_boxes_already_added():
    # IoU is 25 / 100, so NMS keeps both. The small one lies fully inside the large one.
    pair = detections([[0, 0, 10, 10, 0.9, 0], [0, 0, 5, 5, 0.8, 0]])
    result = merge(detections([]), pair, 0.5, 0.7)
    assert result["scores"] == pytest.approx([0.9])


def test_merge_of_nothing_keeps_shapes_and_types():
    result = merge(detections([]), detections([]), 0.5, 0.7)
    assert result["boxes"].shape == (0, 4)
    assert result["boxes"].dtype == np.float32
    assert result["scores"].dtype == np.float32
    assert result["labels"].dtype == np.int64
