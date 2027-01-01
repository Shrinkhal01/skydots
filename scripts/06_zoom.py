"""Do enlarged tiles find the smallest objects? Writes results/phase2_zoom.json and results/phase2_zoom.md.

Each look at the photo is scored alone first: the whole photo, the tiles, and the enlarged tiles.
Then the looks are put together and the average precision is measured.

Example: python3 scripts/06_zoom.py --photos data/VisDrone2019-DET-val
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skydots.boxes import sizes
from skydots.errors import FITS, SURE_SCORE
from skydots.score import SIZE_BUCKETS, bootstrap_ci, bootstrap_mean, evaluate, match_photo, paired_bootstrap
from skydots.tiles import join_simple
from skydots.visdrone import load_truth, photo_paths

report = importlib.import_module("02_report")
percent = report.percent

INPUT_SIZE = {"nano": 416, "s": 640}

# look -> (saved run, from tiles?, zoom). The zoom of the whole photo depends on the photo.
LOOKS = {
    "nano": {
        "whole photo": ("nano_sliced_area", False, None),
        "tiles": ("nano_sliced_area", True, 1),
        "tiles 2x": ("nano_sliced_linear_zoom2", True, 2),
        "tiles 4x": ("nano_sliced_linear_zoom4", True, 4),
    },
    "s": {
        "whole photo": ("s_sliced_area", False, None),
        "tiles": ("s_sliced_area", True, 1),
        "tiles 2x": ("s_sliced_linear_zoom2", True, 2),
    },
}

# Looks that are put together. The first one is the best setting of phase 1.
MIXES = {
    "nano": [
        ["whole photo", "tiles"],
        ["whole photo", "tiles 2x"],
        ["whole photo", "tiles", "tiles 2x"],
        ["whole photo", "tiles", "tiles 2x", "tiles 4x"],
    ],
    "s": [
        ["whole photo", "tiles"],
        ["whole photo", "tiles 2x"],
        ["whole photo", "tiles", "tiles 2x"],
    ],
}

# Steps for the curves. Each one is about 1.4 times larger than the one before.
SIZE_STEPS = [4, 5.7, 8, 11.3, 16, 22.6, 32, 45.3, 64]
GROUPS = {"all classes": None, "person": 0, "car": 2}
NOTHING = {
    "boxes": np.zeros((0, 4), dtype=np.float32),
    "scores": np.zeros(0, dtype=np.float32),
    "labels": np.zeros(0, dtype=np.int64),
}


def load_look(folder, run_name, from_tiles):
    """One look from a saved run: {photo name: detections}, not joined."""
    saved = np.load(folder / f"{run_name}.npz")
    run = {key: saved[key] for key in saved.files}
    look = {}
    for number, name in enumerate(run["photo_names"]):
        wanted = (run["photo_index"] == number) & (run["from_tile"] == from_tiles)
        look[str(name)] = report.choose(run, wanted)
    return look


def put_together(looks):
    """Join several looks with the simple rule of phase 1."""
    joined = {}
    for name in looks[0]:
        together = {key: np.concatenate([look[name][key] for look in looks]) for key in NOTHING}
        joined[name] = join_simple(NOTHING, together)
    return joined


def found_objects(detections, truths):
    """For every object of every photo: did a sure box find it?"""
    found = []
    for name in sorted(truths):
        sure = report.choose(detections[name], detections[name]["scores"] >= SURE_SCORE)
        found.append(match_photo(sure, truths[name], FITS)["truth_found"])
    return np.concatenate(found)


def shrink_factors(folder, input_size):
    """{photo name: how much the whole photo is shrunk for the network}"""
    factors = {}
    for path in photo_paths(folder):
        height, width = cv2.imread(str(path)).shape[:2]
        factors[path.stem] = min(input_size / height, input_size / width)
    return factors


def share_found(found, objects, chosen):
    """Share of the chosen objects that was found, with its 95% interval."""
    result = bootstrap_mean(found[chosen], objects["photo"][chosen], objects["photo_count"])
    result["objects"] = int(chosen.sum())
    return result


def by_photo_size(found, objects):
    """Share found for each size in the photo."""
    result = {}
    for size_name, smallest, too_large in SIZE_BUCKETS:
        chosen = (objects["size"] >= smallest) & (objects["size"] < too_large)
        result[size_name] = share_found(found, objects, chosen)
    return result


def curve(found, objects, size):
    """Share found for each step of this size: in the photo, or as the network sees it."""
    result = {}
    for group_name, label in GROUPS.items():
        in_group = np.ones(len(found), dtype=bool) if label is None else objects["label"] == label
        result[group_name] = []
        for smallest, too_large in zip(SIZE_STEPS, SIZE_STEPS[1:]):
            chosen = in_group & (size >= smallest) & (size < too_large)
            item = share_found(found, objects, chosen)
            item.update({"from": smallest, "to": too_large})
            result[group_name].append(item)
    return result


def measure_looks(model, looks, truths, photos):
    """Score each look alone, by photo size and by network size."""
    shrink = shrink_factors(photos, INPUT_SIZE[model])
    names = sorted(truths)
    counts = [len(truths[name]["boxes"]) for name in names]
    objects = {
        "size": np.concatenate([sizes(truths[name]["boxes"]) for name in names]),
        "label": np.concatenate([truths[name]["labels"] for name in names]),
        "photo": np.repeat(np.arange(len(names)), counts),
        "shrink": np.repeat([shrink[name] for name in names], counts),
        "photo_count": len(names),
    }
    result = {}
    for look_name, look in looks.items():
        found = found_objects(put_together([look]), truths)
        zoom = LOOKS[model][look_name][2]
        enlarged = objects["shrink"] if zoom is None else zoom
        result[look_name] = {
            "by_photo_size": by_photo_size(found, objects),
            "photo_size_curve": curve(found, objects, objects["size"]),
            "network_size_curve": curve(found, objects, objects["size"] * enlarged),
        }
    return result


def measure_mixes(model, looks, truths):
    """Average precision of several looks together, and the gain over phase 1."""
    result = {}
    detections = {}
    for mix in MIXES[model]:
        name = " + ".join(mix)
        detections[name] = put_together([looks[look_name] for look_name in mix])
        scores = evaluate(detections[name], truths)
        result[name] = {key: scores[key] for key in ["ap50", "ap50_95", "per_class", "recall_by_size"]}
        result[name]["ap50_ci"] = bootstrap_ci(detections[name], truths)
    phase_1 = " + ".join(MIXES[model][0])
    for name in detections:
        if name != phase_1:
            result[name]["gain"] = paired_bootstrap(detections[phase_1], detections[name], truths)
    return result, detections


def add_times(mixes, model, times):
    """Time of each mix. A look costs its run, without the whole photo that every run repeats."""
    whole = np.load(times / f"{model}_one_area.npz")["milliseconds"]
    for name, item in mixes.items():
        total = whole.copy()
        for look_name in name.split(" + ")[1:]:
            run_name = LOOKS[model][look_name][0]
            total += np.load(times / f"{run_name}.npz")["milliseconds"] - whole
        item["median_ms"] = float(np.median(total))
        item["timed_photos"] = len(total)


# ---------- tables ----------

def with_interval(item):
    """A share as "33.0 (30.1 to 36.0)". Groups under 50 objects are too small to judge."""
    if item["objects"] < 50:
        return "-"
    return f"{percent(item['value'])} ({percent(item['low'])} to {percent(item['high'])})"


def table(header, rows):
    """A Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def photo_size_table(looks):
    """Share found by size in the photo."""
    rows = []
    for look_name, item in looks.items():
        rows.append([look_name] + [with_interval(cell) for cell in item["by_photo_size"].values()])
    return table(["Found, in %"] + [f"{bucket[0]} px" for bucket in SIZE_BUCKETS], rows)


def network_size_table(looks, group_name):
    """Share found by size as the network sees it."""
    header = ["Found, in %"]
    for smallest, too_large in zip(SIZE_STEPS, SIZE_STEPS[1:]):
        header.append(f"{smallest:g}-{too_large:g}")
    rows = []
    for look_name, item in looks.items():
        rows.append([look_name] + [with_interval(cell) for cell in item["network_size_curve"][group_name]])
    return table(header, rows)


def mix_table(mixes):
    """Accuracy and time of each mix."""
    rows = []
    for name, item in mixes.items():
        ci = item["ap50_ci"]
        gain = "-"
        if "gain" in item:
            low, high = 100 * item["gain"]["low"], 100 * item["gain"]["high"]
            gain = f"{100 * item['gain']['difference']:+.1f} ({low:+.1f} to {high:+.1f})"
        smallest = percent(item["recall_by_size"]["<8"]["recall"])
        interval = f"{percent(ci['low'])} to {percent(ci['high'])}"
        rows.append([name, f"**{percent(item['ap50'])}**", interval, gain, smallest, f"{item['median_ms']:.0f} ms"])
    header = ["Looks", "AP50", "95% CI", "Gain over phase 1", "Found under 8 px, in %", "Median time"]
    return table(header, rows)


def all_tables(results):
    """The whole Markdown file."""
    parts = ["<!-- made by scripts/06_zoom.py, do not edit by hand -->"]
    for model in LOOKS:
        item = results[model]
        parts += [f"## {model}: looks put together", mix_table(item["mixes"])]
        parts += [f"## {model}: each look alone, by size in the photo", photo_size_table(item["looks"])]
        for group_name in GROUPS:
            parts.append(f"## {model}: each look alone, by size as the network sees it, {group_name}")
            parts.append(network_size_table(item["looks"], group_name))
    gain = results["nano with 2x tiles against s with tiles"]
    low, high = 100 * gain["low"], 100 * gain["high"]
    parts.append("## Small model with all looks against the big model with tiles")
    parts.append(f"{100 * gain['difference']:+.1f} AP50 ({low:+.1f} to {high:+.1f})")
    return "\n\n".join(parts) + "\n"


def main():
    """Measure both models and write the two files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", required=True)
    parser.add_argument("--raw", default="results/raw")
    parser.add_argument("--times", help="folder with runs on a quiet computer (default: same as --raw)")
    arguments = parser.parse_args()
    raw = Path(arguments.raw)
    times = Path(arguments.times or arguments.raw)
    truths = load_truth(arguments.photos)

    results = {}
    detections = {}
    for model in LOOKS:
        looks = {}
        for look_name, (run_name, from_tiles, _) in LOOKS[model].items():
            looks[look_name] = load_look(raw, run_name, from_tiles)
        mixes, detections[model] = measure_mixes(model, looks, truths)
        add_times(mixes, model, times)
        results[model] = {"mixes": mixes, "looks": measure_looks(model, looks, truths, arguments.photos)}
        print("done:", model, flush=True)

    small = detections["nano"]["whole photo + tiles + tiles 2x"]
    big = detections["s"]["whole photo + tiles"]
    results["nano with 2x tiles against s with tiles"] = paired_bootstrap(big, small, truths)
    Path("results/phase2_zoom.json").write_text(json.dumps(results, indent=2) + "\n")
    Path("results/phase2_zoom.md").write_text(all_tables(results))


if __name__ == "__main__":
    main()
