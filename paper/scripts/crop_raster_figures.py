"""Crop the qualitative raster panels used in the paper from committed figures."""

from pathlib import Path

from PIL import Image

FIG = Path("paper/figures")
FIG.mkdir(parents=True, exist_ok=True)

# Event activity maps (synthetic / augmented / real); drop the embedded title.
im = Image.open("outputs/diagnostics/event_stats/fig1_activity_examples.png").convert("RGB")
im.crop((0, 52, im.width, im.height)).save(FIG / "event_examples.png")

# One SOHO synthetic validation sample: RGB, RGB+TSS, clipping grid, event activity.
src = Image.open("outputs/figures/example_inputs.png").convert("RGB")
cols = {"rgb": 20, "tss": 367, "clip": 713, "activity": 1406}
for name, x0 in cols.items():
    src.crop((x0, 432, x0 + 327, 432 + 327)).save(FIG / f"input_{name}.png")
