"""Tests for the training script, with two small photos made of noise."""

import argparse
import importlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("torch", reason="PyTorch is only needed for training")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
training = importlib.import_module("09_train")


def make_photos(folder):
    """Two photos in the form of VisDrone, with one car each."""
    (folder / "images").mkdir()
    noise = np.random.default_rng(0).integers(0, 255, (600, 800, 3), dtype=np.uint8)
    truths = {}
    for name in ["a", "b"]:
        cv2.imwrite(str(folder / "images" / f"{name}.jpg"), noise)
        truths[name] = {
            "boxes": np.array([[100, 100, 160, 140]], dtype=np.float32),
            "labels": np.array([2]),
            "ignore": np.zeros((0, 4), dtype=np.float32),
        }
    return training.TrainingPhotos(folder, ["a", "b"], truths, 64, training.RUNS["B_zoom"], seed=0)


def test_reading_in_the_background_works_after_opencv_was_used(tmp_path):
    # OpenCV threads of the main process once made the reading process wait for ever.
    photos = make_photos(tmp_path)
    large = np.zeros((3000, 4000, 3), dtype=np.uint8)
    cv2.cvtColor(cv2.resize(large, (2000, 1500), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    loader = training.make_loader(photos, argparse.Namespace(photos_per_step=2, workers=1))
    loader.timeout = 20
    batches = list(loader)
    assert len(batches) == 1
    images, targets = batches[0]
    assert images.shape == (10, 3, 64, 64)  # 2 photos x 5 pictures
    assert targets.shape[0] == 10


def test_the_same_seed_gives_the_same_pictures(tmp_path):
    photos = make_photos(tmp_path)
    first, again = photos[0], photos[0]
    photos.epoch = 1
    other = photos[0]
    assert all((a[0] == b[0]).all() for a, b in zip(first, again))
    assert any((a[0] != b[0]).any() for a, b in zip(first, other))


def test_learning_rate_rises_then_falls():
    rates = [training.learning_rate_at(step, 10, 5, 80) for step in range(50)]
    highest = training.LEARNING_RATE * 80
    assert rates[0] < 0.02 * highest
    assert rates[9] == pytest.approx(highest)
    assert all(later <= earlier for earlier, later in zip(rates[9:], rates[10:]))
    assert rates[-1] == pytest.approx(0.05 * highest, rel=0.05)


def test_a_short_test_never_gets_the_name_of_a_real_run():
    real = argparse.Namespace(model="nano", run="A_tiles", seed=0, epochs=30, limit=None)
    short = argparse.Namespace(model="nano", run="A_tiles", seed=0, epochs=2, limit=16)
    assert training.run_folder_name(real) == "nano_A_tiles_seed0"
    assert training.run_folder_name(short) == "nano_A_tiles_seed0_2epochs_16photos"
