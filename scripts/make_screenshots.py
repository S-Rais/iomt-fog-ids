"""Render captured terminal output (text files) into terminal-style PNG screenshots.

Usage: python scripts/make_screenshots.py <text_file> <out_png> [title]
Used to produce the evidence images for the task deliverables from REAL command output.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                   "C:/Windows/Fonts/consola.ttf", "/System/Library/Fonts/Menlo.ttc"]


def _font(size):
    for f in FONT_CANDIDATES:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def render(text: str, out: str | Path, title: str = "Terminal — iomt-fog-ids", size: int = 15,
           max_cols: int = 150) -> Path:
    lines = []
    for raw in text.rstrip("\n").splitlines():
        while len(raw) > max_cols:
            lines.append(raw[:max_cols]); raw = "  " + raw[max_cols:]
        lines.append(raw)
    font = _font(size)
    cw = font.getbbox("M")[2]
    lh = int(size * 1.35)
    width = max(60, max((len(x) for x in lines), default=60)) * cw + 40
    height = len(lines) * lh + 70
    img = Image.new("RGB", (width, height), "#0f1720")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, width, 34], fill="#1f2a36")
    for i, c in enumerate(("#ff5f56", "#ffbd2e", "#27c93f")):
        d.ellipse([14 + i * 22, 11, 26 + i * 22, 23], fill=c)
    d.text((90, 9), title, font=_font(13), fill="#c9d1d9")
    y = 48
    for line in lines:
        color = "#c9d1d9"
        s = line.strip()
        if s.startswith("$"):
            color = "#7ee787"
        elif "FAILED" in line or "Error" in line or "NO" == s[-2:]:
            color = "#ff7b72"
        elif s.startswith("[done]") or "passed" in line or s.startswith("PASSED"):
            color = "#7ee787"
        elif s.startswith(("t=", "==", "|", "[train]", "[synthetic]")):
            color = "#79c0ff"
        d.text((20, y), line, font=font, fill=color)
        y += lh
    out = Path(out)
    img.save(out)
    return out


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    render(Path(src).read_text(), dst, sys.argv[3] if len(sys.argv) > 3 else "Terminal — iomt-fog-ids")
