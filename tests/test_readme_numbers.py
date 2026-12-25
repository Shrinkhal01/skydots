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
