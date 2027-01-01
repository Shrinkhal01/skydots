"""Compares all finished training runs. Writes results/phase3.md and results/phase3_gains.json.

Example: python3 scripts/10_compare.py --photos data/VisDrone2019-DET-val
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from skydots.classes import CLASS_NAMES
from skydots.score import paired_bootstrap
from skydots.visdrone import load_truth

zoom_report = importlib.import_module("06_zoom")

RUN_NAMES = ["before", "A_tiles", "B_zoom", "C_rare"]
# Which run is compared with which: always one change.
STEPS = [("before", "A_tiles"), ("A_tiles", "B_zoom"), ("B_zoom", "C_rare")]
SEEN = ["whole photo", "tiles", "tiles 2x"]
MIX_NAMES = ["whole photo", "whole photo + tiles", "whole photo + tiles + tiles 2x"]
MAIN_MIX = MIX_NAMES[2]
MAX_SEEDS = 10


def read_runs(model):
    """All finished runs of one model: {run name: {seed: summary}}"""
    runs = {}
    for run_name in RUN_NAMES:
        for seed in range(MAX_SEEDS):  # short tests have longer names, so they are not read
            path = ROOT / f"results/phase3/{model}_{run_name}_seed{seed}.json"
            if path.exists():
                runs.setdefault(run_name, {})[seed] = json.loads(path.read_text())
    return runs


def load_found(model, run_name, seed):
    """The joined boxes of one run, for all three looks together."""
    file = np.load(ROOT / f"results/raw/phase3/{model}_{run_name}_seed{seed}/found.npz")
    saved = {key: file[key] for key in file.files}  # unpack once, not once for each photo
    looks = []
    for look_number in range(len(SEEN)):
        look = {}
        for photo_number, photo_name in enumerate(saved["photo_names"]):
            wanted = (saved["look"] == look_number) & (saved["photo"] == photo_number)
            look[str(photo_name)] = {key: saved[key][wanted] for key in ["boxes", "scores", "labels"]}
        looks.append(look)
    return zoom_report.put_together(looks)


def measure_steps(model, runs, truths):
    """The gain of each change, for each seed, with a 95% interval over the photos."""
    gains = {}
    for old_name, new_name in STEPS:
        if old_name not in runs or new_name not in runs:
            continue
        gains[f"{old_name} -> {new_name}"] = {}
        for seed in runs[new_name]:
            old_seed = 0 if old_name == "before" else seed
            if old_seed not in runs[old_name]:
                continue
            old = load_found(model, old_name, old_seed)
            new = load_found(model, new_name, seed)
            gains[f"{old_name} -> {new_name}"][seed] = paired_bootstrap(old, new, truths)
    return gains


def over_seeds(values):
    """Mean and range over the seeds, in percent: "25.1 (24.8 to 25.4)"."""
    values = [100 * value for value in values if value is not None]
    if len(values) == 0:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.1f}"
    return f"{np.mean(values):.1f} ({min(values):.1f} to {max(values):.1f})"


def score_table(runs):
    """AP50 of every run with each mix of looks, and the share of easy objects found."""
    rows = []
    for run_name, seeds in runs.items():
        row = [run_name, str(len(seeds))]
        for mix_name in MIX_NAMES:
            row.append(over_seeds([item["scores"][mix_name]["ap50"] for item in seeds.values()]))
        easy = [item["scores"][MAIN_MIX]["easy_objects"]["all classes"]["value"] for item in seeds.values()]
        row.append(over_seeds(easy))
        rows.append(row)
    return zoom_report.table(["Run", "Seeds"] + MIX_NAMES + ["Easy objects found, in %"], rows)


def class_table(runs):
    """AP50 of every class, all three looks together."""
    rows = []
    for run_name, seeds in runs.items():
        row = [run_name]
        for class_name in CLASS_NAMES:
            values = [item["scores"][MAIN_MIX]["per_class"][class_name]["ap50"] for item in seeds.values()]
            row.append(over_seeds(values))
        rows.append(row)
    return zoom_report.table(["Run"] + CLASS_NAMES, rows)


def gain_table(gains):
    """What each single change won."""
    rows = []
    for step_name, seeds in gains.items():
        for seed, item in seeds.items():
            low, high = 100 * item["low"], 100 * item["high"]
            clear = "yes" if low > 0 or high < 0 else "no"
            rows.append([step_name, str(seed), f"{100 * item['difference']:+.1f} ({low:+.1f} to {high:+.1f})", clear])
    return zoom_report.table(["Change", "Seed", "Gain in AP50 (95% interval)", "Clear?"], rows)


def main():
    """Write the tables of every model that has finished runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", required=True)
    arguments = parser.parse_args()
    truths = load_truth(arguments.photos)
    parts = ["<!-- made by scripts/10_compare.py, do not edit by hand -->"]
    all_gains = {}
    for model in ["nano", "s"]:
        runs = read_runs(model)
        if len(runs) == 0:
            continue
        gains = measure_steps(model, runs, truths)
        all_gains[model] = gains
        parts += [f"## {model}: AP50, mean over the seeds (lowest to highest)", score_table(runs)]
        parts += [f"## {model}: what each single change won", gain_table(gains)]
        parts += [f"## {model}: AP50 of each class, all looks together", class_table(runs)]
    (ROOT / "results/phase3.md").write_text("\n\n".join(parts) + "\n")
    (ROOT / "results/phase3_gains.json").write_text(json.dumps(all_gains, indent=2) + "\n")
    print("\n\n".join(parts))


if __name__ == "__main__":
    main()
