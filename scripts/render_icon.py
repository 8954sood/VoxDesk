#!/usr/bin/env python3
"""Render the source SVG into a multi-resolution Windows/Qt icon (PySide6)."""
from pathlib import Path
import struct

from PySide6.QtCore import QBuffer, QIODevice
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

ICONS = Path(__file__).resolve().parents[1] / "voxdesk" / "assets" / "icons"
SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)


def main():
    svg = QSvgRenderer(str(ICONS / "voxdesk.svg"))
    if not svg.isValid():
        raise ValueError("Invalid VoxDesk SVG")
    entries, frames = [], []
    offset = 6 + 16 * len(SIZES)
    for size in SIZES:
        image = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(0)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        svg.render(painter)
        painter.end()
        out = QBuffer()
        out.open(QIODevice.OpenModeFlag.WriteOnly)
        if not image.save(out, "PNG"):
            raise RuntimeError(f"Couldn't render {size}px icon")
        frame = bytes(out.data())
        entries.append(struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(frame), offset))
        frames.append(frame)
        offset += len(frame)
    (ICONS / "voxdesk.ico").write_bytes(struct.pack("<HHH", 0, 1, len(entries)) + b"".join(entries + frames))


if __name__ == "__main__":
    main()
