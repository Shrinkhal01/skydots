"""Tests for the VisDrone loader, with a tiny made-up annotation file."""

import numpy as np

from skydots.visdrone import load_truth, photo_paths, read_annotation, without_places_of

LINES = [
    "10,20,30,40,1,1,0,0",    # pedestrian -> person
    "50,60,10,20,1,5,0,1,",   # van -> car, with a comma at the end
    "100,100,40,50,0,0,0,0",  # ignored region
    "200,100,10,10,1,7,0,0",  # tricycle has no partner
    "300,100,10,10,0,4,0,0",  # a car with score 0
    "5,5,0,10,1,4,0,0",       # no width
    "5,5,10,0,1,4,0,0",       # no height
    "",
]


def make_dataset(folder):
    """Write two photos and their annotations into a folder."""
    (folder / "images").mkdir()
    (folder / "annotations").mkdir()
    (folder / "images" / "b.jpg").write_bytes(b"")
    (folder / "images" / "a.jpg").write_bytes(b"")
    (folder / "annotations" / "a.txt").write_text("\n".join(LINES))
    (folder / "annotations" / "b.txt").write_text("")


def test_objects_become_corner_boxes_with_our_labels(tmp_path):
    make_dataset(tmp_path)
    truth = read_annotation(tmp_path / "annotations" / "a.txt")
    assert truth["boxes"].tolist() == [[10, 20, 40, 60], [50, 60, 60, 80]]
    assert truth["labels"].tolist() == [0, 2]


def test_the_occlusion_mark_is_kept_for_each_object(tmp_path):
    make_dataset(tmp_path)
    truths = load_truth(tmp_path)
    assert truths["a"]["occlusion"].tolist() == [0, 1]
    assert truths["b"]["occlusion"].tolist() == []


def test_regions_unknown_classes_and_score_zero_are_ignored(tmp_path):
    make_dataset(tmp_path)
    truth = read_annotation(tmp_path / "annotations" / "a.txt")
    expected = [[100, 100, 140, 150], [200, 100, 210, 110], [300, 100, 310, 110]]
    assert truth["ignore"].tolist() == expected


def test_empty_file_gives_empty_arrays_with_the_right_shape(tmp_path):
    make_dataset(tmp_path)
    truth = load_truth(tmp_path)["b"]
    assert truth["boxes"].shape == (0, 4)
    assert truth["labels"].shape == (0,)
    assert truth["ignore"].shape == (0, 4)


def test_array_types(tmp_path):
    make_dataset(tmp_path)
    truth = load_truth(tmp_path)["a"]
    assert truth["boxes"].dtype == np.float32
    assert truth["labels"].dtype == np.int64
    assert truth["ignore"].dtype == np.float32


def test_photos_are_sorted_and_have_the_names_of_the_truth(tmp_path):
    make_dataset(tmp_path)
    names = [path.stem for path in photo_paths(tmp_path)]
    assert names == ["a", "b"]
    assert sorted(load_truth(tmp_path)) == names


def test_photos_of_a_place_that_others_use_are_left_out():
    # The first number of a name is the place. Place 0000072 appears in both lists.
    training = ["0000072_00000_d_0000001", "0000072_00137_d_0000002", "0000099_00000_d_0000001"]
    validation = ["0000072_02834_d_0000003", "0000001_02999_d_0000005"]
    assert without_places_of(training, validation) == ["0000099_00000_d_0000001"]
