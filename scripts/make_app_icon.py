"""Draw the editor's application icon: ``aquakin_ui/icons/app/aquakin.png``, ``.ico``, ``.icns``.

The icon is the unit icons' aerated tank (an open-topped vessel, a water line
and rising bubbles) in white on a blue rounded tile, so the application reads
as the same family as the canvas. The window (Dock, taskbar) and the launchers
use it. Run this script after changing the drawing and commit both files;
it needs Pillow (installed with matplotlib by the ``test`` extra).

Usage::

    python scripts/make_app_icon.py
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent.parent / "aquakin_ui" / "icons" / "app"

#: The drawing is made at this many times the output size, then reduced, for smooth edges.
SUPERSAMPLE = 4
#: The output size in pixels (macOS asks for 1024 at most).
SIZE = 1024
#: The Windows icon's sizes.
ICO_SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]

TOP = (37, 120, 196)  # the tile's colour at the top ...
BOTTOM = (14, 70, 128)  # ... and at the bottom
WHITE = (255, 255, 255, 255)


def draw(size: int = SIZE) -> Image.Image:
    """The icon at ``size`` pixels square, on a transparent background.

    The tile leaves a tenth of the size free on each side (the margin macOS's
    own icons keep), with corners of about a fifth of its width.
    """
    s = size * SUPERSAMPLE
    u = s / 24  # one unit of the unit icons' 24-unit grid, on this canvas
    margin = s * 0.1
    tile = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    gradient = Image.new("RGBA", (1, s))
    for y in range(s):
        f = y / (s - 1)
        gradient.putpixel((0, y), tuple(round(a + (b - a) * f) for a, b in zip(TOP, BOTTOM, strict=True)) + (255,))
    gradient = gradient.resize((s, s))
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (margin, margin, s - margin, s - margin), radius=(s - 2 * margin) * 0.225, fill=255
    )
    tile.paste(gradient, (0, 0), mask)

    pen = ImageDraw.Draw(tile)
    width = round(1.1 * u)
    # The tank: an open-topped vessel, drawn on the central 12 units.
    left, right, top, bottom, r = 6 * u, 18 * u, 6.5 * u, 17.5 * u, 2 * u
    quarter = [a * math.pi / 40 for a in range(21)]  # 0 to 90 degrees
    vessel = [(left, top)]
    vessel += [(left + r - r * math.cos(a), bottom - r + r * math.sin(a)) for a in quarter]
    vessel += [(right - r + r * math.sin(a), bottom - r + r * math.cos(a)) for a in quarter]
    vessel += [(right, top)]
    pen.line(vessel, fill=WHITE, width=width, joint="curve")
    for x, y in vessel:  # a round pen: no notch where two segments meet, round ends
        pen.ellipse((x - width / 2, y - width / 2, x + width / 2, y + width / 2), fill=WHITE)
    # The water line: a gentle wave across the vessel.
    xs = [left + i * (right - left) / 60 for i in range(61)]
    wave = [(x, 9.5 * u + 0.45 * u * math.sin((x - left) / (right - left) * 4 * math.pi)) for x in xs]
    pen.line(wave, fill=WHITE, width=round(0.8 * u), joint="curve")
    # Bubbles rising from the floor.
    for cx, cy, br in ((9.5, 15, 1.1), (12.5, 13, 0.85), (14.8, 15.4, 0.95), (11.2, 11.4, 0.6)):
        pen.ellipse(((cx - br) * u, (cy - br) * u, (cx + br) * u, (cy + br) * u), fill=WHITE)
    return tile.resize((size, size), Image.Resampling.LANCZOS)


def main() -> None:
    """Write the PNG (the window, Linux), the ``.ico`` (Windows) and the ``.icns`` (macOS)."""
    OUT.mkdir(parents=True, exist_ok=True)
    icon = draw()
    icon.save(OUT / "aquakin.png", optimize=True)
    icon.save(OUT / "aquakin.ico", sizes=ICO_SIZES)
    icon.save(OUT / "aquakin.icns")
    print(f"wrote aquakin.png, .ico and .icns in {OUT}")


if __name__ == "__main__":
    main()
