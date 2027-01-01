"""Tests for the error sorting. Every example is small enough to check on paper."""

import numpy as np

from skydots.errors import (
    covered_share,
    list_objects,
    repair,
    sort_false_alarms,
    sort_misses,
    wrong_names,
)

PERSON, BICYCLE, CAR, MOTORCYCLE = 0, 1, 2, 3


def det(rows):
    """Rows of (x1, y1, x2, y2, score, label) as the detections of one photo."""
    table = np.array(rows, dtype=np.float32).reshape(-1, 6)
    return {"boxes": table[:, :4], "scores": table[:, 4], "labels": table[:, 5].astype(np.int64)}


def truth(rows, ignore=()):
    """Rows of (x1, y1, x2, y2, label) as the truth of one photo."""
    table = np.array(rows, dtype=np.float32).reshape(-1, 5)
    return {
        "boxes": table[:, :4],
        "labels": table[:, 4].astype(np.int64),
        "ignore": np.array(ignore, dtype=np.float32).reshape(-1, 4),
    }


def scores_of(found):
    """The scores as plain numbers with one decimal place."""
    return [round(float(score), 1) for score in found["scores"]]


ONE_CAR = truth([(0, 0, 10, 10, CAR)])


# ---------- why was an object missed? ----------

def test_a_sure_fitting_box_means_found():
    assert sort_misses(det([(0, 0, 10, 10, 0.9, CAR)]), ONE_CAR).tolist() == ["found"]


def test_a_fitting_box_below_the_score_limit_means_unsure():
    assert sort_misses(det([(0, 0, 10, 10, 0.2, CAR)]), ONE_CAR).tolist() == ["unsure"]


def test_a_fitting_box_with_another_name_means_wrong_class():
    assert sort_misses(det([(0, 0, 10, 10, 0.9, PERSON)]), ONE_CAR).tolist() == ["wrong class"]


def test_a_box_that_only_touches_means_loose_box():
    # Shared 10 x 4 = 40, together 100 + 100 - 40 = 160, IoU 0.25.
    assert sort_misses(det([(0, 6, 10, 16, 0.9, CAR)]), ONE_CAR).tolist() == ["loose box"]


def test_one_box_for_two_objects_means_shared_box():
    two_cars = truth([(0, 0, 10, 10, CAR), (0, 2, 10, 12, CAR)])
    # The box fits both cars (IoU 1.0 and 80 / 120 = 0.67), but it can only count for one.
    found = det([(0, 0, 10, 10, 0.9, CAR)])
    assert sort_misses(found, two_cars).tolist() == ["found", "shared box"]


def test_no_box_near_means_not_seen():
    assert sort_misses(det([(50, 50, 60, 60, 0.9, CAR)]), ONE_CAR).tolist() == ["not seen"]
    assert sort_misses(det([]), ONE_CAR).tolist() == ["not seen"]


def test_the_box_of_a_neighbour_does_not_explain_a_miss():
    # The person on the motorcycle is found. Nobody saw the motorcycle itself.
    rider = truth([(0, 0, 10, 10, PERSON), (0, 2, 10, 12, MOTORCYCLE)])
    found = det([(0, 0, 10, 10, 0.9, PERSON)])
    assert sort_misses(found, rider).tolist() == ["found", "not seen"]


def test_a_photo_without_objects_has_no_misses():
    assert sort_misses(det([(0, 0, 10, 10, 0.9, CAR)]), truth([])).tolist() == []


# ---------- what is wrong with a false alarm? ----------

def test_each_kind_of_false_alarm():
    found = det([
        (0, 0, 10, 10, 0.9, CAR),      # fits the car
        (0, 1, 10, 11, 0.8, CAR),      # fits the same car again
        (0, 0, 10, 10, 0.7, PERSON),   # fits, but a car is no person
        (0, 6, 10, 16, 0.6, CAR),      # IoU 0.25
        (50, 50, 60, 60, 0.5, CAR),    # nothing there
        (0, 6, 10, 16, 0.4, PERSON),   # IoU 0.25 and the wrong name
    ])
    kinds, _ = sort_false_alarms(found, ONE_CAR)
    assert kinds.tolist() == ["right", "double", "wrong class", "loose box", "background", "both wrong"]


def test_a_false_alarm_in_an_ignore_box_is_dropped():
    scene = truth([(0, 0, 10, 10, CAR)], ignore=[(50, 50, 90, 90)])
    kinds, _ = sort_false_alarms(det([(50, 50, 60, 60, 0.5, CAR)]), scene)
    assert kinds.tolist() == ["dropped"]


def test_without_objects_everything_is_background():
    kinds, _ = sort_false_alarms(det([(0, 0, 10, 10, 0.5, CAR)]), truth([]))
    assert kinds.tolist() == ["background"]


def test_the_target_is_the_object_the_box_was_meant_for():
    scene = truth([(0, 0, 10, 10, CAR), (100, 100, 110, 110, CAR)])
    found = det([(100, 106, 110, 116, 0.6, CAR), (0, 0, 10, 10, 0.5, PERSON)])
    kinds, targets = sort_false_alarms(found, scene)
    assert kinds.tolist() == ["loose box", "wrong class"]
    assert targets.tolist() == [1, 0]


# ---------- repairs ----------

def test_repairing_a_loose_box_puts_it_on_the_object():
    fixed, _ = repair(det([(0, 6, 10, 16, 0.6, CAR)]), ONE_CAR, "loose box")
    assert fixed["boxes"].tolist() == [[0, 0, 10, 10]]


def test_repairing_a_wrong_class_changes_only_the_name():
    fixed, _ = repair(det([(0, 1, 10, 11, 0.6, PERSON)]), ONE_CAR, "wrong class")
    assert fixed["labels"].tolist() == [CAR]
    assert fixed["boxes"].tolist() == [[0, 1, 10, 11]]


def test_a_repaired_box_is_removed_when_the_object_is_already_found():
    found = det([(0, 0, 10, 10, 0.9, CAR), (0, 6, 10, 16, 0.6, CAR)])
    fixed, _ = repair(found, ONE_CAR, "loose box")
    assert scores_of(fixed) == [0.9]


def test_only_the_best_of_two_loose_boxes_is_repaired():
    found = det([(0, 6, 10, 16, 0.5, CAR), (6, 0, 16, 10, 0.6, CAR)])
    fixed, _ = repair(found, ONE_CAR, "loose box")
    assert scores_of(fixed) == [0.6]


def test_repairing_background_or_doubles_removes_them():
    found = det([(0, 0, 10, 10, 0.9, CAR), (0, 1, 10, 11, 0.8, CAR), (50, 50, 60, 60, 0.5, CAR)])
    without_doubles, _ = repair(found, ONE_CAR, "double")
    without_background, _ = repair(found, ONE_CAR, "background")
    assert scores_of(without_doubles) == [0.9, 0.5]
    assert scores_of(without_background) == [0.9, 0.8]


def test_repairing_not_seen_takes_the_unseen_objects_out_of_the_truth():
    scene = truth([(0, 0, 10, 10, CAR), (100, 100, 110, 110, CAR), (200, 0, 210, 10, CAR)])
    # First car: found. Second: a loose box is near, another repair can reach it. Third: nothing.
    found = det([(0, 0, 10, 10, 0.9, CAR), (100, 106, 110, 116, 0.6, CAR)])
    _, smaller = repair(found, scene, "not seen")
    assert smaller["boxes"][:, 0].tolist() == [0, 100]
    assert smaller["labels"].tolist() == [CAR, CAR]


def test_repair_does_not_change_its_input():
    found = det([(0, 6, 10, 16, 0.6, CAR)])
    repair(found, ONE_CAR, "loose box")
    assert found["boxes"].tolist() == [[0, 6, 10, 16]]


# ---------- crowds ----------

def test_covered_share_is_the_largest_part_under_one_neighbour():
    boxes = [[0, 0, 10, 10], [5, 0, 15, 10], [0, 8, 10, 18], [100, 100, 110, 110]]
    # Box 0: half under box 1, a fifth under box 2. Box 3 stands alone.
    assert covered_share(boxes).round(2).tolist() == [0.5, 0.5, 0.2, 0.0]


def test_covered_share_of_one_or_no_object():
    assert covered_share([[0, 0, 10, 10]]).tolist() == [0.0]
    assert covered_share(np.zeros((0, 4))).tolist() == []


# ---------- one table of all objects ----------

def test_list_objects_puts_all_photos_into_one_table():
    first = truth([(0, 0, 10, 10, CAR), (5, 0, 15, 10, PERSON)])
    first["occlusion"] = np.array([0, 2])
    second = truth([(0, 0, 4, 9, CAR)])
    second["occlusion"] = np.array([1])
    dets = {"a": det([(0, 0, 10, 10, 0.9, CAR)]), "b": det([])}
    table = list_objects(dets, {"a": first, "b": second})
    assert table["photo"].tolist() == [0, 0, 1]
    assert table["label"].tolist() == [CAR, PERSON, CAR]
    assert table["size"].tolist() == [10, 10, 6]
    assert table["covered"].tolist() == [0.5, 0.5, 0]
    assert table["hidden"].tolist() == [0, 2, 1]
    assert table["reason"].tolist() == ["found", "not seen", "not seen"]


# ---------- which wrong name? ----------

def test_wrong_name_is_the_name_with_the_best_score():
    found = det([(0, 0, 10, 10, 0.4, PERSON), (0, 0, 10, 10, 0.7, MOTORCYCLE)])
    assert wrong_names(found, ONE_CAR).tolist() == [MOTORCYCLE]


def test_wrong_name_is_minus_one_when_the_reason_is_another():
    two_cars = truth([(0, 0, 10, 10, CAR), (100, 100, 110, 110, CAR)])
    assert wrong_names(det([(0, 0, 10, 10, 0.9, CAR)]), two_cars).tolist() == [-1, -1]
