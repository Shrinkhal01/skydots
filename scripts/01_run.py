"""Runs one setting over the photos and saves all detections and times.

Example: python3 scripts/01_run.py --model nano --mode sliced --photos data/VisDrone2019-DET-val --models models
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skydots.detector import Detector
from skydots.predict import look_twice, one_pass
from skydots.tiles import join_trusted
from skydots.visdrone import photo_paths

SCORE_LIMIT = 0.05
THREADS = 1
WARM_UP_RUNS = 3
PROGRESS_STEP = 50


def read_arguments():
    """Read the settings from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["nano", "s"], required=True)
    parser.add_argument("--mode", choices=["one", "sliced"], required=True)
    parser.add_argument("--resize", choices=["linear", "area"], default="linear")
    parser.add_argument("--zoom", type=int, default=1, help="2 cuts tiles of half the size and enlarges them")
    parser.add_argument("--photos", required=True, help="dataset folder that contains images/")
    parser.add_argument("--models", required=True, help="folder with the yolox_*.onnx files")
    parser.add_argument("--limit", type=int, help="use only the first N photos")
    parser.add_argument("--out", default="results/raw")
    return parser.parse_args()


def read_photo(path):
    """Read one photo, or stop with a clear message."""
    image = cv2.imread(str(path))
    if image is None:
        raise SystemExit(f"Cannot read the photo {path}")
    return image


def run_one_photo(detector, image, mode, zoom):
    """Return raw detections, number of tiles and milliseconds for one photo."""
    start = time.perf_counter()
    if mode == "one":
        whole = one_pass(detector, image, SCORE_LIMIT)
        from_tiles = nothing_found()
        tile_count = 0
    else:
        whole, from_tiles, tile_count = look_twice(detector, image, SCORE_LIMIT, zoom=zoom)
        join_trusted(whole, from_tiles)  # joining belongs to the measured time
    milliseconds = (time.perf_counter() - start) * 1000
    return with_source(whole, from_tiles), tile_count, milliseconds


def nothing_found():
    """An empty set of detections."""
    return {
        "boxes": np.zeros((0, 4), dtype=np.float32),
        "scores": np.zeros(0, dtype=np.float32),
        "labels": np.zeros(0, dtype=np.int64),
    }


def with_source(whole, from_tiles):
    """Put raw detections together and remember which ones came from a tile."""
    return {
        "boxes": np.concatenate([whole["boxes"], from_tiles["boxes"]]),
        "scores": np.concatenate([whole["scores"], from_tiles["scores"]]),
        "labels": np.concatenate([whole["labels"], from_tiles["labels"]]),
        "from_tile": np.repeat([False, True], [len(whole["scores"]), len(from_tiles["scores"])]),
    }


def run_all(detector, paths, mode, zoom):
    """Run over all photos and collect the results in lists."""
    results = {"found": [], "tile_counts": [], "milliseconds": []}
    for number, path in enumerate(paths, start=1):
        image = read_photo(path)
        found, tile_count, milliseconds = run_one_photo(detector, image, mode, zoom)
        results["found"].append(found)
        results["tile_counts"].append(tile_count)
        results["milliseconds"].append(milliseconds)
        if number % PROGRESS_STEP == 0:
            print(f"{number} of {len(paths)} photos", flush=True)
    return results


def save_detections(file_path, paths, results):
    """Save the detections of all photos in one compressed file."""
    found = results["found"]
    counts = [len(item["scores"]) for item in found]
    np.savez_compressed(
        file_path,
        photo_names=np.array([path.stem for path in paths]),
        photo_index=np.repeat(np.arange(len(paths)), counts),
        boxes=np.concatenate([item["boxes"] for item in found]),
        scores=np.concatenate([item["scores"] for item in found]),
        labels=np.concatenate([item["labels"] for item in found]),
        from_tile=np.concatenate([item["from_tile"] for item in found]),
        milliseconds=np.array(results["milliseconds"]),
        tile_counts=np.array(results["tile_counts"]),
    )


def cpu_name():
    """Return the name of the processor on Linux or on a Mac."""
    if platform.system() == "Darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.check_output(command, text=True).strip()
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.exists():
        for line in cpu_info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":")[1].strip()
    return platform.processor()


def describe_run(arguments, detector, paths, results):
    """Collect the settings and the machine information."""
    return {
        "model": arguments.model,
        "mode": arguments.mode,
        "resize": arguments.resize,
        "zoom": arguments.zoom,
        "limit": arguments.limit,
        "photo_count": len(paths),
        "input_size": detector.input_size,
        "score_limit": SCORE_LIMIT,
        "median_milliseconds": float(np.median(results["milliseconds"])),
        "machine": {
            "cpu": cpu_name(),
            "cores": os.cpu_count(),
            "threads": THREADS,
            "system": platform.platform(),
            "onnxruntime": onnxruntime.__version__,
        },
    }


def main():
    """Run one setting and save its two result files."""
    arguments = read_arguments()
    paths = photo_paths(arguments.photos)[:arguments.limit]
    if len(paths) == 0:
        raise SystemExit(f"No photos in {arguments.photos}/images")

    cv2.setNumThreads(THREADS)
    model_path = Path(arguments.models, f"yolox_{arguments.model}.onnx")
    detector = Detector(model_path, threads=THREADS, resize=arguments.resize)
    first_photo = read_photo(paths[0])
    for _ in range(WARM_UP_RUNS):
        detector.detect(first_photo, SCORE_LIMIT)

    results = run_all(detector, paths, arguments.mode, arguments.zoom)

    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{arguments.model}_{arguments.mode}_{arguments.resize}"
    if arguments.zoom > 1:
        name += f"_zoom{arguments.zoom}"
    save_detections(out / f"{name}.npz", paths, results)
    description = describe_run(arguments, detector, paths, results)
    (out / f"{name}.json").write_text(json.dumps(description, indent=2) + "\n")
    print(f"Saved {out / name}: median {description['median_milliseconds']:.1f} ms per photo")


if __name__ == "__main__":
    main()
