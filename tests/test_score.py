import numpy as np
import pytest

from skydots.score import (
    average_precision,
    bootstrap_ci,
    bootstrap_mean,
    evaluate,
    match_photo,
    paired_bootstrap,
)


def det(rows):
    """Rows of (x1, y1, x2, y2, score, label) as the detections of one photo."""
    table = np.array(rows, dtype=np.float32).reshape(-1, 6)
    return {
        "boxes": table[:, :4],
        "scores": table[:, 4],
        "labels": table[:, 5].astype(np.int64),
    }


def truth(rows, ignore=()):
    """Rows of (x1, y1, x2, y2, label) as the truth of one photo."""
    table = np.array(rows, dtype=np.float32).reshape(-1, 5)
    return {
        "boxes": table[:, :4],
        "labels": table[:, 4].astype(np.int64),
        "ignore": np.array(ignore, dtype=np.float32).reshape(-1, 4),
    }


def random_photo(rng, objects=12, false_alarms=10):
    """Objects, moved copies of some of them, and boxes at random places."""
    corner = rng.uniform(0, 500, (objects, 2))
    size = rng.uniform(5, 120, (objects, 2))
    boxes = np.hstack([corner, corner + size])
    labels = rng.integers(0, 6, objects)

    found = rng.random(objects) < 0.8
    moved = boxes[found] + rng.normal(0, 0.08, (found.sum(), 4)) * np.tile(size[found], 2)
    corner = rng.uniform(0, 500, (false_alarms, 2))
    wrong = np.hstack([corner, corner + rng.uniform(5, 120, (false_alarms, 2))])
    det_boxes = np.vstack([moved, moved + 2, wrong])
    det_labels = np.concatenate([labels[found], labels[found], rng.integers(0, 6, false_alarms)])
    detections = {
        "boxes": det_boxes.astype(np.float32),
        "scores": rng.random(len(det_boxes)).astype(np.float32),
        "labels": det_labels,
    }
    objects = {
        "boxes": boxes.astype(np.float32),
        "labels": labels,
        "ignore": np.zeros((0, 4), dtype=np.float32),
    }
    return detections, objects


def random_photos(seed, count):
    """Lists of detections and truths of several random photos."""
    rng = np.random.default_rng(seed)
    pairs = [random_photo(rng) for _ in range(count)]
    return [pair[0] for pair in pairs], [pair[1] for pair in pairs]


# ---------- matching one photo ----------

def test_each_truth_is_used_once_and_the_best_score_wins():
    result = match_photo(
        det([[0, 0, 10, 10, 0.6, 0], [0, 0, 10, 10, 0.9, 0]]),
        truth([[0, 0, 10, 10, 0]]),
        0.5,
    )
    assert result["tp"].tolist() == [False, True]
    assert result["dropped"].tolist() == [False, False]
    assert result["truth_found"].tolist() == [True]


def test_wrong_class_does_not_match():
    result = match_photo(det([[0, 0, 10, 10, 0.9, 1]]), truth([[0, 0, 10, 10, 0]]), 0.5)
    assert result["tp"].tolist() == [False]
    assert result["truth_found"].tolist() == [False]


def test_iou_equal_to_the_limit_is_a_match():
    detections = det([[0, 0, 10, 5, 0.9, 0]])
    objects = truth([[0, 0, 10, 10, 0]])
    assert match_photo(detections, objects, 0.5)["tp"].tolist() == [True]
    assert match_photo(detections, objects, 0.55)["tp"].tolist() == [False]


def test_second_detection_takes_the_next_best_free_truth():
    # Both detections like truth 0 most. IoU of the second with truth 1 is 80 / 120 = 0.67.
    result = match_photo(
        det([[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10, 0.8, 0]]),
        truth([[0, 0, 10, 10, 0], [2, 0, 12, 10, 0]]),
        0.5,
    )
    assert result["tp"].tolist() == [True, True]


def test_two_equally_good_truths_use_the_last_one_like_coco():
    # IoU is 80 / 120 with both.
    result = match_photo(
        det([[10, 0, 20, 10, 0.9, 0]]),
        truth([[8, 0, 18, 10, 0], [12, 0, 22, 10, 0]]),
        0.5,
    )
    assert result["truth_found"].tolist() == [False, True]


def test_unmatched_detection_half_inside_an_ignore_box_is_dropped():
    result = match_photo(
        det([[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10.5, 0.8, 0]]),
        truth([], ignore=[[0, 5, 100, 10]]),
        0.5,
    )
    # First: 50 / 100 lies inside. Second: 50 / 105, a little less than half.
    assert result["dropped"].tolist() == [True, False]


def test_matched_detection_inside_an_ignore_box_still_counts():
    result = match_photo(
        det([[0, 0, 10, 10, 0.9, 0]]),
        truth([[0, 0, 10, 10, 0]], ignore=[[0, 0, 100, 100]]),
        0.5,
    )
    assert result["tp"].tolist() == [True]
    assert result["dropped"].tolist() == [False]


# ---------- average precision ----------

def test_average_precision_by_hand():
    # Hit, miss, hit. Precision 1, 1/2, 2/3 at recall 1/2, 1/2, 1.
    # 51 recall points (0.00 to 0.50) read 1, the other 50 read 2/3.
    value = average_precision(np.array([0.7, 0.9, 0.8]), np.array([True, True, False]), 2)
    assert value == pytest.approx((51 * 1 + 50 * 2 / 3) / 101)


def test_average_precision_when_half_of_the_objects_are_missed():
    assert average_precision(np.array([0.9]), np.array([True]), 2) == pytest.approx(51 / 101)


def test_average_precision_without_detections_is_zero():
    assert average_precision(np.zeros(0), np.zeros(0, dtype=bool), 3) == 0.0


def test_average_precision_without_truth_does_not_exist():
    assert np.isnan(average_precision(np.array([0.9]), np.array([False]), 0))


# ---------- evaluate ----------

def test_perfect_detections_score_one():
    result = evaluate([det([[0, 0, 10, 10, 0.9, 0]])], [truth([[0, 0, 10, 10, 0]])])
    assert result["ap50"] == pytest.approx(1.0)
    assert result["ap50_95"] == pytest.approx(1.0)


def test_iou_of_0_72_counts_for_five_of_ten_limits():
    # 72 / 100. Limits 0.50, 0.55, 0.60, 0.65 and 0.70 accept it.
    result = evaluate([det([[0, 0, 10, 7.2, 0.9, 0]])], [truth([[0, 0, 10, 10, 0]])])
    assert result["ap50"] == pytest.approx(1.0)
    assert result["ap50_95"] == pytest.approx(0.5)


def test_class_without_truth_is_left_out_of_the_mean():
    # A false bus. No bus exists in the truth, so only person counts.
    result = evaluate(
        [det([[0, 0, 10, 10, 0.9, 0], [50, 50, 90, 90, 0.9, 4]])],
        [truth([[0, 0, 10, 10, 0]])],
    )
    assert result["ap50"] == pytest.approx(1.0)
    assert result["per_class"]["person"] == {"ap50": 1.0, "ap50_95": 1.0, "truths": 1}
    assert result["per_class"]["bus"] == {"ap50": None, "ap50_95": None, "truths": 0}


def test_dropped_detection_does_not_lower_the_score():
    detections = [det([[50, 50, 60, 60, 0.9, 0], [0, 0, 10, 10, 0.8, 0]])]
    objects = [[0, 0, 10, 10, 0]]
    without = evaluate(detections, [truth(objects)])
    with_ignore = evaluate(detections, [truth(objects, ignore=[[40, 40, 70, 70]])])
    assert without["ap50"] == pytest.approx(0.5)
    assert with_ignore["ap50"] == pytest.approx(1.0)


def test_recall_by_size():
    objects = truth([
        [0, 0, 4, 4, 0],            # size 4, found
        [100, 0, 108, 8, 0],        # size 8, missed
        [200, 0, 204, 25, 0],       # size sqrt(4 * 25) = 10, found
        [300, 0, 316, 16, 0],       # size 16, found with a score that is too low
        [400, 0, 432, 32, 0],       # size 32, wrong class
        [0, 200, 96, 296, 0],       # size 96, found
    ])
    detections = det([
        [0, 0, 4, 4, 0.9, 0],
        [200, 0, 204, 25, 0.5, 0],
        [300, 0, 316, 16, 0.2, 0],
        [400, 0, 432, 32, 0.9, 1],
        [0, 200, 96, 296, 0.9, 0],
    ])
    result = evaluate([detections], [objects])["recall_by_size"]
    assert result == {
        "<8": {"truths": 1, "found": 1, "recall": 1.0},
        "8-16": {"truths": 2, "found": 1, "recall": 0.5},
        "16-32": {"truths": 1, "found": 0, "recall": 0.0},
        "32-96": {"truths": 1, "found": 0, "recall": 0.0},
        ">=96": {"truths": 1, "found": 1, "recall": 1.0},
    }


def test_recall_score_limit_is_a_parameter():
    detections = [det([[0, 0, 4, 4, 0.2, 0]])]
    objects = [truth([[0, 0, 4, 4, 0]])]
    strict = evaluate(detections, objects)
    loose = evaluate(detections, objects, recall_score_limit=0.1)
    assert strict["recall_by_size"]["<8"]["recall"] == 0.0
    assert loose["recall_by_size"]["<8"]["recall"] == 1.0
    assert loose["recall_by_size"]["8-16"]["recall"] is None


def test_photos_can_be_given_by_name_in_any_order():
    good = det([[0, 0, 10, 10, 0.9, 0]])
    objects = truth([[0, 0, 10, 10, 0]])
    result = evaluate({"b": det([]), "a": good}, {"a": objects, "b": truth([])})
    assert result["ap50"] == pytest.approx(1.0)


def test_a_missing_photo_is_an_error():
    objects = truth([[0, 0, 10, 10, 0]])
    with pytest.raises(ValueError):
        evaluate({"a": det([])}, {"a": objects, "b": objects})
    with pytest.raises(ValueError):
        evaluate([det([])], [objects, objects])


# ---------- the official COCO code as an independent judge ----------

def coco_scores(dets, truths):
    """AP50 and AP50:95 of pycocotools for the same photos."""
    coco = pytest.importorskip("pycocotools.coco")
    cocoeval = pytest.importorskip("pycocotools.cocoeval")
    annotations = []
    results = []
    for photo in range(len(truths)):
        for box, label in zip(truths[photo]["boxes"].astype(float), truths[photo]["labels"]):
            x1, y1, x2, y2 = box
            annotations.append({
                "id": len(annotations) + 1,
                "image_id": photo,
                "category_id": int(label),
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1),
                "iscrowd": 0,
            })
        rows = zip(dets[photo]["boxes"].astype(float), dets[photo]["scores"], dets[photo]["labels"])
        for box, score, label in rows:
            x1, y1, x2, y2 = box
            results.append({
                "image_id": photo,
                "category_id": int(label),
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": float(score),
            })
    judge_truth = coco.COCO()
    judge_truth.dataset = {
        "info": {},
        "images": [{"id": photo} for photo in range(len(truths))],
        "categories": [{"id": label} for label in range(6)],
        "annotations": annotations,
    }
    judge_truth.createIndex()
    judge = cocoeval.COCOeval(judge_truth, judge_truth.loadRes(results), "bbox")
    judge.params.maxDets = [100000]
    judge.params.areaRng = [[0, 1e10]]
    judge.params.areaRngLbl = ["all"]
    judge.evaluate()
    judge.accumulate()
    # Shape: IoU limits, recall points, classes, areas, maxDets. -1 marks a class without truth.
    precision = judge.eval["precision"][:, :, :, 0, 0]
    has_truth = precision[0, 0] > -1
    return precision[0][:, has_truth].mean(), precision[:, :, has_truth].mean()


@pytest.mark.parametrize("seed", range(8))
def test_same_result_as_pycocotools(seed):
    dets, truths = random_photos(seed, 30)
    ap50, ap50_95 = coco_scores(dets, truths)
    result = evaluate(dets, truths)
    assert 0.05 < ap50 < 0.95
    assert result["ap50"] == pytest.approx(ap50, abs=1e-6)
    assert result["ap50_95"] == pytest.approx(ap50_95, abs=1e-6)


def test_same_result_as_pycocotools_when_a_class_has_no_truth():
    dets, truths = random_photos(3, 20)
    for photo in truths:
        photo["labels"][photo["labels"] == 4] = 0
    ap50, ap50_95 = coco_scores(dets, truths)
    result = evaluate(dets, truths)
    assert result["per_class"]["bus"]["ap50"] is None
    assert result["ap50"] == pytest.approx(ap50, abs=1e-6)
    assert result["ap50_95"] == pytest.approx(ap50_95, abs=1e-6)


# ---------- bootstrap ----------

def test_bootstrap_of_perfect_detections_has_no_spread():
    dets = [det([[0, 0, 10, 10, 0.9, 0]])] * 5
    truths = [truth([[0, 0, 10, 10, 0]])] * 5
    result = bootstrap_ci(dets, truths, rounds=50)
    assert result["value"] == pytest.approx(1.0)
    assert result["low"] == pytest.approx(1.0)
    assert result["high"] == pytest.approx(1.0)


def test_bootstrap_equals_the_slow_way_that_really_repeats_the_photos():
    dets, truths = random_photos(1, 12)
    rng = np.random.default_rng(7)
    slow = []
    for _ in range(40):
        drawn = rng.integers(0, 12, 12)
        world = evaluate([dets[i] for i in drawn], [truths[i] for i in drawn])
        slow.append(world["ap50"])
    fast = bootstrap_ci(dets, truths, rounds=40, seed=7)
    assert fast["value"] == pytest.approx(evaluate(dets, truths)["ap50"])
    assert fast["low"] == pytest.approx(np.percentile(slow, 2.5))
    assert fast["high"] == pytest.approx(np.percentile(slow, 97.5))


def test_bootstrap_repeats_itself_with_the_same_seed():
    dets, truths = random_photos(2, 10)
    first = bootstrap_ci(dets, truths, rounds=30, seed=1)
    assert first == bootstrap_ci(dets, truths, rounds=30, seed=1)
    assert first != bootstrap_ci(dets, truths, rounds=30, seed=2)


def test_paired_bootstrap_of_a_method_with_itself_is_zero():
    dets, truths = random_photos(4, 10)
    result = paired_bootstrap(dets, dets, truths, rounds=30)
    assert result == {"difference": 0.0, "low": 0.0, "high": 0.0}


def test_paired_bootstrap_uses_the_same_photos_for_both_methods():
    dets_a, truths = random_photos(5, 10)
    dets_b = [{**d, "scores": d["scores"][::-1]} for d in dets_a]
    rng = np.random.default_rng(3)
    slow = []
    for _ in range(40):
        drawn = rng.integers(0, 10, 10)
        world = [truths[i] for i in drawn]
        a = evaluate([dets_a[i] for i in drawn], world)["ap50"]
        b = evaluate([dets_b[i] for i in drawn], world)["ap50"]
        slow.append(b - a)
    fast = paired_bootstrap(dets_a, dets_b, truths, rounds=40, seed=3)
    assert fast["low"] == pytest.approx(np.percentile(slow, 2.5))
    assert fast["high"] == pytest.approx(np.percentile(slow, 97.5))


# ---------- mean of something per object ----------

def test_bootstrap_mean_gives_the_plain_mean():
    result = bootstrap_mean([1, 0, 1, 1], photo=[0, 0, 1, 2], photo_count=3)
    assert result["value"] == 0.75
    assert result["low"] <= 0.75 <= result["high"]


def test_bootstrap_mean_has_no_width_when_all_objects_are_equal():
    result = bootstrap_mean([1, 1, 1], photo=[0, 1, 2], photo_count=3)
    assert (result["value"], result["low"], result["high"]) == (1.0, 1.0, 1.0)


def test_bootstrap_mean_draws_photos_and_not_objects():
    # 100 objects in 2 photos. All objects of one photo agree, so there are only 2 independent facts.
    photo = np.repeat([0, 1], 50)
    result = bootstrap_mean(photo == 0, photo, photo_count=2)
    assert result["low"] == 0.0
    assert result["high"] == 1.0


def test_bootstrap_mean_of_nothing_is_none():
    assert bootstrap_mean([], photo=[], photo_count=3) == {"value": None, "low": None, "high": None}


def test_paired_bootstrap_can_use_another_truth_for_the_second_method():
    photos = 4
    found = [det([(0, 0, 10, 10, 0.9, 2)]) for _ in range(photos)]
    two_cars = [truth([(0, 0, 10, 10, 2), (50, 50, 60, 60, 2)]) for _ in range(photos)]
    one_car = [truth([(0, 0, 10, 10, 2)]) for _ in range(photos)]
    result = paired_bootstrap(found, found, two_cars, rounds=20, truths_b=one_car)
    # Half of the cars found: 51 of the 101 recall points. All found: 101 of 101.
    assert result["difference"] == pytest.approx(1 - 51 / 101)
