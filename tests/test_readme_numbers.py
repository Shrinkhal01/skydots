"""The numbers in the README must be the measured ones."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_readme_shows_the_measured_ap50_and_times():
    settings = json.loads((ROOT / "results/phase1.json").read_text())["settings"]
    readme = (ROOT / "README.md").read_text()
    for name in ["s, one look, area", "nano, tiles, simple"]:
        item = settings[name]
        low, high = item["ap50_ci"]["low"], item["ap50_ci"]["high"]
        assert f"{100 * item['ap50']:.1f}" in readme
        assert f"{100 * low:.1f} to {100 * high:.1f}" in readme
        assert f"{item['median_ms']:.0f} ms" in readme


def read_result(name):
    """One result file."""
    return json.loads((ROOT / "results" / name).read_text())


def interval(item, digits=1):
    """A difference in AP50 points as "+3.3 (+2.8 to +3.7)"."""
    values = [100 * item[key] for key in ["difference", "low", "high"]]
    return f"{values[0]:+.{digits}f} ({values[1]:+.{digits}f} to {values[2]:+.{digits}f})"


def test_phase_2_shows_the_measured_zoom_numbers():
    mixes = read_result("phase2_zoom.json")
    notes = (ROOT / "docs/PHASE_2.md").read_text()
    readme = (ROOT / "README.md").read_text()
    for model in ["nano", "s"]:
        item = mixes[model]["mixes"]["whole photo + tiles + tiles 2x"]
        assert f"{100 * item['ap50']:.1f}" in notes
        assert interval(item["gain"]) in notes
        assert f"{item['median_ms']:.0f} ms" in notes
    small = mixes["nano"]["mixes"]["whole photo + tiles + tiles 2x"]
    assert f"{100 * small['ap50']:.1f}" in readme
    assert interval(small["gain"]) in readme


def test_phase_2_shows_the_measured_repair_values():
    why = read_result("phase2_why.json")
    notes = (ROOT / "docs/PHASE_2.md").read_text()
    for kind in ["not seen", "loose box", "wrong class"]:
        small = 100 * why["nano, tiles, simple"]["repairs"][kind]["difference"]
        big = 100 * why["s, tiles, simple"]["repairs"][kind]["difference"]
        assert f"| **{kind}** | **{small:+.1f}** | **{big:+.1f}** |" in notes


def test_phase_2_shows_the_measured_reasons():
    reasons = read_result("phase2_why.json")["nano, tiles, simple"]["reasons"]
    notes = (ROOT / "docs/PHASE_2.md").read_text()
    for reason in ["found", "unsure", "wrong class", "loose box", "shared box", "not seen"]:
        row = [line for line in notes.splitlines() if f"| {reason} |" in line][0]
        assert f"| {100 * reasons[reason]:.1f}% |" in row
