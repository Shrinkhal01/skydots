"""Why are objects missed? Writes results/phase2_why.json and results/phase2_why.md.

Example: python3 scripts/04_why.py --photos data/VisDrone2019-DET-val
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skydots.classes import CLASS_NAMES
from skydots.errors import MISS_REASONS, REPAIRS, list_objects, repair, sort_false_alarms, wrong_names
from skydots.score import SIZE_BUCKETS, bootstrap_mean, evaluate, paired_bootstrap
from skydots.visdrone import load_truth

report = importlib.import_module("02_report")
percent = report.percent

SETTINGS = ["nano, one look, area", "nano, tiles, simple", "s, one look, area", "s, tiles, simple"]
WITH_TILES = ["nano, tiles, simple", "s, tiles, simple"]

HIDDEN_NAMES = ["nothing hidden", "up to half hidden", "more than half hidden"]

# Name, smallest covered share, first share that is too large
CROWD_BUCKETS = [("alone", 0, 1e-9), ("touched", 1e-9, 0.3), ("crowded", 0.3, 1.01)]

# The crowd question is asked for one size only, so that size cannot explain the answer.
CROWD_SIZE = ("16-32", 16, 32)

# An object is easy when it is at least this large, not hidden, and stands alone.
EASY_SIZE = 32


def between(values, smallest, too_large):
    """Which values lie in this bucket."""
    return (values >= smallest) & (values < too_large)


def share_of_reasons(objects, chosen):
    """Share of each reason among the chosen objects, and how many objects there are."""
    result = {"objects": int(chosen.sum())}
    for reason in MISS_REASONS:
        result[reason] = float((objects["reason"][chosen] == reason).mean())
    return result


def found_share(objects, chosen, photo_count):
    """Share of the chosen objects that was found, with its 95% interval."""
    found = objects["reason"][chosen] == "found"
    result = bootstrap_mean(found, objects["photo"][chosen], photo_count)
    result["objects"] = int(chosen.sum())
    return result


def repair_values(detections, truths):
    """AP50 won if one kind of error did not exist, with its 95% interval, and the gain of each class."""
    before = evaluate(detections, truths)["per_class"]
    result = {}
    for kind in REPAIRS:
        fixed_detections = {}
        fixed_truths = {}
        for photo in truths:
            fixed_detections[photo], fixed_truths[photo] = repair(detections[photo], truths[photo], kind)
        result[kind] = paired_bootstrap(detections, fixed_detections, truths, truths_b=fixed_truths)
        after = evaluate(fixed_detections, fixed_truths)["per_class"]
        result[kind]["per_class"] = {name: after[name]["ap50"] - before[name]["ap50"] for name in CLASS_NAMES}
    return result


def crowd_or_hidden(objects, photo_count):
    """Share found for each hidden mark and each crowd bucket, for objects of one size."""
    right_size = between(objects["size"], CROWD_SIZE[1], CROWD_SIZE[2])
    groups = {"all classes": right_size}
    for label in [0, 2]:  # person and car, the two classes with enough objects
        groups[CLASS_NAMES[label]] = right_size & (objects["label"] == label)
    result = {}
    for group_name, in_group in groups.items():
        result[group_name] = {}
        for mark, hidden_name in enumerate(HIDDEN_NAMES):
            row = {}
            for crowd_name, smallest, too_large in CROWD_BUCKETS:
                in_crowd = between(objects["covered"], smallest, too_large)
                chosen = in_group & (objects["hidden"] == mark) & in_crowd
                row[crowd_name] = found_share(objects, chosen, photo_count)
            result[group_name][hidden_name] = row
    return result


def easy_objects(objects, photo_count):
    """Share found among objects with no excuse: large, not hidden, alone."""
    easy = (objects["size"] >= EASY_SIZE) & (objects["hidden"] == 0) & (objects["covered"] == 0)
    result = {"all classes": found_share(objects, easy, photo_count)}
    for label, class_name in enumerate(CLASS_NAMES):
        result[class_name] = found_share(objects, easy & (objects["label"] == label), photo_count)
    return result


def count_wrong_names(detections, truths):
    """For each class: how often a missed object got each other name."""
    counts = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    for photo, truth in truths.items():
        names = wrong_names(detections[photo], truth)
        for label, name in zip(truth["labels"], names):
            if name >= 0:
                counts[label, name] += 1
    return counts.tolist()


def count_names_of_boxes(detections, truths):
    """For each name: on which real objects do the boxes with this name lie? Right boxes are included."""
    counts = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    for photo, truth in truths.items():
        kinds, targets = sort_false_alarms(detections[photo], truth)
        said = detections[photo]["labels"]
        for number in np.flatnonzero(kinds == "right"):
            counts[said[number], said[number]] += 1
        for number in np.flatnonzero(kinds == "wrong class"):
            real = truth["labels"][targets[number]]
            counts[real, said[number]] += 1
    return counts.tolist()


def analyse(detections, truths):
    """All numbers of one setting."""
    objects = list_objects(detections, truths)
    photo_count = len(truths)
    everything = np.ones(len(objects["size"]), dtype=bool)
    by_size = {}
    by_class = {}
    for size_name, smallest, too_large in SIZE_BUCKETS:
        right_size = between(objects["size"], smallest, too_large)
        by_size[size_name] = share_of_reasons(objects, right_size)
        by_class[size_name] = {}
        for label, class_name in enumerate(CLASS_NAMES):
            chosen = right_size & (objects["label"] == label)
            by_class[size_name][class_name] = found_share(objects, chosen, photo_count)
    return {
        "reasons": share_of_reasons(objects, everything),
        "reasons_by_size": by_size,
        "found_by_size_and_class": by_class,
        "repairs": repair_values(detections, truths),
        "easy_objects": easy_objects(objects, photo_count),
        "crowd_or_hidden": crowd_or_hidden(objects, photo_count),
        "wrong_names": count_wrong_names(detections, truths),
        "names_of_boxes": count_names_of_boxes(detections, truths),
    }


# ---------- tables ----------

def table(header, rows):
    """A Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def with_interval(item):
    """Share found as "33.0 (30.1 to 36.0)". Groups under 50 objects are too small to judge."""
    if item["objects"] < 50:
        return f"too few ({item['objects']})"
    return f"{percent(item['value'])} ({percent(item['low'])} to {percent(item['high'])})"


def reason_row(name, item):
    """One row with the share of every reason."""
    return [name] + [percent(item[reason]) for reason in MISS_REASONS] + [str(item["objects"])]


def repair_table(results):
    """What each repair is worth."""
    rows = []
    for kind in REPAIRS:
        row = [kind]
        for name in WITH_TILES:
            item = results[name]["repairs"][kind]
            low, high = 100 * item["low"], 100 * item["high"]
            row.append(f"{100 * item['difference']:+.1f} ({low:+.1f} to {high:+.1f})")
        rows.append(row)
    return table(["If this error did not exist"] + WITH_TILES, rows)


def repair_class_table(repairs):
    """What each repair is worth for each class."""
    rows = []
    for kind, item in repairs.items():
        rows.append([kind] + [f"{100 * item['per_class'][name]:+.1f}" for name in CLASS_NAMES])
    return table(["If this error did not exist"] + CLASS_NAMES, rows)


def crowd_table(rows_of_group):
    """Hidden mark against crowd."""
    crowd_names = [bucket[0] for bucket in CROWD_BUCKETS]
    rows = []
    for hidden_name, row in rows_of_group.items():
        rows.append([hidden_name] + [with_interval(row[crowd_name]) for crowd_name in crowd_names])
    return table(["Found, in %"] + crowd_names, rows)


def class_table(found_by_size_and_class):
    """Share found by size and class."""
    rows = []
    for size_name, row in found_by_size_and_class.items():
        rows.append([f"{size_name} px"] + [with_interval(row[name]) for name in CLASS_NAMES])
    return table(["Found, in %"] + CLASS_NAMES, rows)


def easy_table(results):
    """Share found among the easy objects."""
    columns = ["all classes"] + CLASS_NAMES
    rows = []
    for name in WITH_TILES:
        item = results[name]["easy_objects"]
        rows.append([name] + [with_interval(item[column]) for column in columns])
    counts = [str(item[column]["objects"]) for column in columns]
    rows.append(["*number of objects*"] + counts)
    return table(["Found, in %"] + columns, rows)


def name_table(counts):
    """Which wrong names were given."""
    rows = []
    for label, class_name in enumerate(CLASS_NAMES):
        rows.append([class_name] + [str(count) for count in counts[label]])
    return table(["Real object, called ->"] + CLASS_NAMES, rows)


def all_tables(results):
    """The whole Markdown file."""
    reason_header = ["Share of all objects, in %"] + MISS_REASONS + ["objects"]
    parts = [
        "<!-- made by scripts/04_why.py, do not edit by hand -->",
        "## What happened to each object",
        table(reason_header, [reason_row(name, results[name]["reasons"]) for name in SETTINGS]),
    ]
    for name in WITH_TILES:
        by_size = results[name]["reasons_by_size"]
        parts.append(f"## The same by size: {name}")
        parts.append(table(reason_header, [reason_row(f"{size} px", row) for size, row in by_size.items()]))
    parts += ["## What each repair is worth, in AP50 points (95% interval)", repair_table(results)]
    for name in WITH_TILES:
        parts += [f"## The same for each class: {name}", repair_class_table(results[name]["repairs"])]
    for name in WITH_TILES:
        parts += [f"## Found by size and class: {name}", class_table(results[name]["found_by_size_and_class"])]
    parts += [f"## Easy objects: {EASY_SIZE} px or more, nothing hidden, alone", easy_table(results)]
    for name in WITH_TILES:
        for group_name, rows in results[name]["crowd_or_hidden"].items():
            title = f"## Crowded or hidden? {name}, {CROWD_SIZE[0]} px, {group_name}"
            parts += [title, crowd_table(rows)]
    for name in WITH_TILES:
        parts += [f"## Missed objects, which wrong name did they get? {name}", name_table(results[name]["wrong_names"])]
    for name in WITH_TILES:
        parts += [f"## All fitting boxes, right and wrong names: {name}", name_table(results[name]["names_of_boxes"])]
    return "\n\n".join(parts) + "\n"


def main():
    """Analyse four settings and write the two files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", required=True)
    parser.add_argument("--raw", default="results/raw")
    arguments = parser.parse_args()
    truths = load_truth(arguments.photos)
    results = {}
    for name in SETTINGS:
        run_name, rule = report.SETTINGS[name]
        detections, _ = report.load_detections(Path(arguments.raw), run_name, rule)
        results[name] = analyse(detections, truths)
        print("done:", name, flush=True)
    Path("results/phase2_why.json").write_text(json.dumps(results, indent=2) + "\n")
    Path("results/phase2_why.md").write_text(all_tables(results))


if __name__ == "__main__":
    main()
