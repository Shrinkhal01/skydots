"""Scores all saved runs and writes results/phase1.json and results/phase1_tables.md.

Example: python3 scripts/02_report.py --photos data/VisDrone2019-DET-val
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skydots.score import bootstrap_ci, evaluate, paired_bootstrap
from skydots.tiles import JOIN_RULES
from skydots.visdrone import load_truth

SIZES = ["<8", "8-16", "16-32", "32-96", ">=96"]

# name -> (saved run, joining rule)
SETTINGS = {
    "nano, one look, linear": ("nano_one_linear", None),
    "nano, one look, area": ("nano_one_area", None),
    "nano, tiles, simple": ("nano_sliced_area", "simple"),
    "nano, tiles, whole_first": ("nano_sliced_area", "whole_first"),
    "nano, tiles, trusted": ("nano_sliced_area", "trusted"),
    "s, one look, linear": ("s_one_linear", None),
    "s, one look, area": ("s_one_area", None),
    "s, tiles, simple": ("s_sliced_area", "simple"),
    "s, tiles, whole_first": ("s_sliced_area", "whole_first"),
    "s, tiles, trusted": ("s_sliced_area", "trusted"),
}

# question -> (before, after)
COMPARISONS = {
    "Better resize, nano": ("nano, one look, linear", "nano, one look, area"),
    "Better resize, s": ("s, one look, linear", "s, one look, area"),
    "Tiles, nano": ("nano, one look, area", "nano, tiles, simple"),
    "Tiles, s": ("s, one look, area", "s, tiles, simple"),
    "Rule trusted against whole_first, nano": ("nano, tiles, whole_first", "nano, tiles, trusted"),
    "Rule trusted against whole_first, s": ("s, tiles, whole_first", "s, tiles, trusted"),
    "Rule trusted against simple, nano": ("nano, tiles, simple", "nano, tiles, trusted"),
    "Rule trusted against simple, s": ("s, tiles, simple", "s, tiles, trusted"),
    "Bigger model, one look": ("nano, one look, area", "s, one look, area"),
    "Small model with tiles against big model with one look": ("s, one look, area", "nano, tiles, simple"),
}


def choose(run, wanted):
    """Take some rows of a saved run as detections."""
    return {key: run[key][wanted] for key in ["boxes", "scores", "labels"]}


def load_detections(folder, run_name, rule):
    """Read one run and return {photo name: detections}, joined with the given rule."""
    saved = np.load(folder / f"{run_name}.npz")
    run = {key: saved[key] for key in saved.files}
    detections = {}
    for number, name in enumerate(run["photo_names"]):
        in_photo = run["photo_index"] == number
        whole = choose(run, in_photo & ~run["from_tile"])
        from_tiles = choose(run, in_photo & run["from_tile"])
        if rule is None:
            detections[str(name)] = whole
        else:
            detections[str(name)] = JOIN_RULES[rule](whole, from_tiles)
    return detections, run


def score_setting(detections, run, truths):
    """All numbers of one setting."""
    result = evaluate(detections, truths)
    result["ap50_ci"] = bootstrap_ci(detections, truths)
    result["median_ms"] = float(np.median(run["milliseconds"]))
    result["slowest_5_percent_ms"] = float(np.percentile(run["milliseconds"], 95))
    result["mean_tiles"] = float(run["tile_counts"].mean())
    return result


def percent(value):
    """0.1234 -> 12.3"""
    return "none" if value is None else f"{100 * value:.1f}"


def results_table(settings):
    """Accuracy and time of every setting."""
    lines = ["| Setting | AP50 | 95% CI | AP50:95 | Median time | Slowest 5% |", "|---|---|---|---|---|---|"]
    for name, item in settings.items():
        ci = item["ap50_ci"]
        lines.append(
            f"| {name} | **{percent(item['ap50'])}** | {percent(ci['low'])} to {percent(ci['high'])} "
            f"| {percent(item['ap50_95'])} | {item['median_ms']:.0f} ms | {item['slowest_5_percent_ms']:.0f} ms |"
        )
    return "\n".join(lines)


def size_table(settings):
    """Share of objects found, by size."""
    lines = ["| Setting | " + " | ".join(f"{size} px" for size in SIZES) + " |", "|---" * 6 + "|"]
    for name, item in settings.items():
        cells = [percent(item["recall_by_size"][size]["recall"]) for size in SIZES]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    first = next(iter(settings.values()))
    counts = [str(first["recall_by_size"][size]["truths"]) for size in SIZES]
    lines.append("| *number of objects* | " + " | ".join(counts) + " |")
    return "\n".join(lines)


def class_table(settings):
    """AP50 of every class."""
    first = next(iter(settings.values()))
    names = list(first["per_class"])
    lines = ["| Setting | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for name, item in settings.items():
        lines.append(f"| {name} | " + " | ".join(percent(item["per_class"][c]["ap50"]) for c in names) + " |")
    counts = [str(first["per_class"][c]["truths"]) for c in names]
    lines.append("| *number of objects* | " + " | ".join(counts) + " |")
    return "\n".join(lines)


def comparison_table(comparisons):
    """Differences on the same photos."""
    lines = ["| Question | Change in AP50 | 95% CI | Clear? |", "|---|---|---|---|"]
    for name, item in comparisons.items():
        clear = "yes" if item["low"] > 0 or item["high"] < 0 else "no"
        lines.append(
            f"| {name} | {100 * item['difference']:+.1f} | {100 * item['low']:+.1f} to {100 * item['high']:+.1f} | {clear} |"
        )
    return "\n".join(lines)


def main():
    """Score everything and write the two files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", required=True)
    parser.add_argument("--raw", default="results/raw")
    arguments = parser.parse_args()
    raw = Path(arguments.raw)
    truths = load_truth(arguments.photos)

    all_detections = {}
    settings = {}
    for name, (run_name, rule) in SETTINGS.items():
        detections, run = load_detections(raw, run_name, rule)
        all_detections[name] = detections
        settings[name] = score_setting(detections, run, truths)
        print(name, percent(settings[name]["ap50"]), flush=True)

    comparisons = {}
    for question, (before, after) in COMPARISONS.items():
        comparisons[question] = paired_bootstrap(all_detections[before], all_detections[after], truths)

    machine = json.loads((raw / "nano_one_area.json").read_text())["machine"]
    summary = {"photos": len(truths), "machine": machine, "settings": settings, "comparisons": comparisons}
    Path("results/phase1.json").write_text(json.dumps(summary, indent=2) + "\n")

    tables = [
        "<!-- made by scripts/02_report.py, do not edit by hand -->",
        "## Accuracy and time", results_table(settings),
        "## Differences, measured on the same photos", comparison_table(comparisons),
        "## Objects found by size (score above 0.3)", size_table(settings),
        "## AP50 by class", class_table(settings),
    ]
    Path("results/phase1_tables.md").write_text("\n\n".join(tables) + "\n")


if __name__ == "__main__":
    main()
