import numpy as np

from skydots.tiles import JOIN_RULES

CAR = 2


def found(rows):
    """Build detections from (x1, y1, x2, y2, score) rows, all of them cars."""
    table = np.array(rows, dtype=np.float32).reshape(-1, 5)
    return {"boxes": table[:, :4], "scores": table[:, 4], "labels": np.full(len(table), CAR)}


def best_score(result):
    return round(float(result["scores"].max()), 2)


def test_a_weak_whole_box_must_not_delete_a_strong_tile_box():
    whole = found([(100, 100, 120, 120, 0.07)])
    tiles = found([(101, 100, 121, 120, 0.85)])
    assert best_score(JOIN_RULES["whole_first"](whole, tiles)) == 0.07  # the flaw we found
    assert best_score(JOIN_RULES["trusted"](whole, tiles)) == 0.85
    assert best_score(JOIN_RULES["simple"](whole, tiles)) == 0.85


def test_an_object_wider_than_a_tile_stays_one_object():
    whole = found([(0, 0, 600, 400, 0.4)])
    tiles = found([(0, 0, 416, 400, 0.8), (184, 0, 600, 400, 0.7)])
    assert len(JOIN_RULES["trusted"](whole, tiles)["scores"]) == 1
    assert len(JOIN_RULES["whole_first"](whole, tiles)["scores"]) == 1
    assert len(JOIN_RULES["simple"](whole, tiles)["scores"]) > 1  # IoU alone does not see it


def test_every_rule_works_with_nothing_found():
    nothing = found([])
    for rule in JOIN_RULES.values():
        assert len(rule(nothing, nothing)["scores"]) == 0
