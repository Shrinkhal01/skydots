"""Draws the two charts of phase 2 from the saved numbers (needs: pip install matplotlib).

Example: python3 scripts/08_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "results"
WIDTH = 7.2  # inches

REASON_COLOURS = {
    "found": "#1B6CA8",
    "unsure": "#8FC1E3",
    "wrong class": "#F2C14E",
    "loose box": "#E07B39",
    "not seen": "#B9B9B9",
}
SMALLEST_LABEL = 0.06  # no number on parts below 6%

# look -> colour, marker, line
LOOK_STYLES = {
    "whole photo": ("#6B6B6B", "s", ":"),
    "tiles": ("#1B6CA8", "o", "-"),
    "tiles 2x": ("#D1603D", "^", "--"),
    "tiles 4x": ("#5B3A8C", "D", "-."),
}
GRID_CELL = 8


def set_style():
    """Plain style with small, readable text."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "axes.titlelocation": "left",
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def draw_reasons(by_size):
    """One bar for each size, cut into the reasons."""
    figure, axes = plt.subplots(figsize=(WIDTH, 2.9), layout="constrained")
    size_names = list(by_size)
    for row, size_name in enumerate(size_names):
        start = 0
        for reason, colour in REASON_COLOURS.items():
            share = by_size[size_name][reason]
            axes.barh(row, share, left=start, color=colour, edgecolor="white", height=0.72)
            if share >= SMALLEST_LABEL:
                text_colour = "white" if reason == "found" else "black"
                axes.text(start + share / 2, row, f"{100 * share:.0f}", ha="center", va="center",
                          color=text_colour, fontsize=8)
            start += share
    labels = [f"{name} px  (n = {by_size[name]['objects']:,})" for name in size_names]
    axes.set_yticks(range(len(size_names)), labels)
    axes.invert_yaxis()
    axes.set_xlim(0, 1)
    axes.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
    axes.set_xlabel("Share of the objects of this size, in %")
    axes.set_ylabel("Object size in the photo")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour) for colour in REASON_COLOURS.values()]
    figure.legend(handles, list(REASON_COLOURS), loc="outside upper center", ncols=5)
    return figure


def draw_curve(axes, looks, curve_name, group_name):
    """Share found against size, one line for each look."""
    for look_name, item in looks.items():
        colour, marker, line = LOOK_STYLES[look_name]
        points = [point for point in item[curve_name][group_name] if point["objects"] >= 50]
        middles = [(point["from"] * point["to"]) ** 0.5 for point in points]
        values = [100 * point["value"] for point in points]
        below = [100 * (point["value"] - point["low"]) for point in points]
        above = [100 * (point["high"] - point["value"]) for point in points]
        axes.errorbar(middles, values, yerr=[below, above], color=colour, marker=marker, linestyle=line,
                      markersize=4, linewidth=1.3, elinewidth=0.8, label=look_name)
    axes.set_xscale("log", base=2)
    axes.set_xticks([4, 8, 16, 32, 64], ["4", "8", "16", "32", "64"])
    axes.set_xlim(4, 64)
    axes.set_ylim(-3, 90)
    axes.grid(axis="y", color="#E5E5E5", linewidth=0.6)
    axes.set_axisbelow(True)


def draw_zoom(looks):
    """Left: size in the photo. Right: size as the network sees it. One row for each class."""
    figure, grid = plt.subplots(2, 2, figsize=(WIDTH, 5.0), sharey=True, layout="constrained")
    for row, (group_name, title) in enumerate([("person", "People"), ("car", "Cars")]):
        left, right = grid[row]
        draw_curve(left, looks, "photo_size_curve", group_name)
        draw_curve(right, looks, "network_size_curve", group_name)
        right.axvspan(4, GRID_CELL, color="#F1ECE4", zorder=0)
        left.set_ylabel(f"{title} found, in %")
    right_top = grid[0][1]
    right_top.text(4.25, 86, "smaller than\none grid cell", va="top", fontsize=8)
    grid[1][0].set_xlabel("Object size in the photo, in pixels")
    grid[1][1].set_xlabel("Object size as the network sees it, in pixels")
    handles, labels = grid[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=4)
    return figure


def main():
    """Draw both charts."""
    set_style()
    why = json.loads((RESULTS / "phase2_why.json").read_text())
    zoom = json.loads((RESULTS / "phase2_zoom.json").read_text())
    draw_reasons(why["nano, tiles, simple"]["reasons_by_size"]).savefig(RESULTS / "phase2_reasons.png")
    draw_zoom(zoom["nano"]["looks"]).savefig(RESULTS / "phase2_zoom.png")


if __name__ == "__main__":
    main()
