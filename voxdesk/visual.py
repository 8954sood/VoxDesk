"""VoxDesk's desktop visual tokens and reusable lightweight comparison waveform."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygon
from PySide6.QtWidgets import QComboBox, QLabel, QProgressBar, QVBoxLayout, QWidget


PALETTES = {
    "dark": dict(bg="#121212", surface="#1a1a1a", raised="#252525", line="#343434",
                 text="#f0f0ee", subtle="#bdbdb9", dim="#999995", accent="#b1e453",
                 primary="#a8dc49", hover="#bef264", primary_text="#151a0e",
                 active="#232a18", mint="#b1e453", raw="#a3a39c", amber="#f0bc68",
                 focus="#cdf58a", plot="#101010", disabled="#92928d"),
    "light": dict(bg="#eeeeeb", surface="#fafaf8", raised="#eaeae7", line="#cececa",
                  text="#20221d", subtle="#53554e", dim="#62655d", accent="#4d720b",
                  primary="#486813", hover="#54761c", primary_text="#ffffff",
                  active="#e1ebd2", mint="#507614", raw="#71746a", amber="#85490d",
                  focus="#6e9222", plot="#e4e5df", disabled="#5e6059"),
}


def role(widget, name):
    widget.setProperty("uiRole", name)
    return widget


def label(text, name="secondary"):
    return role(QLabel(text), name)


def card():
    w = role(QWidget(), "card")
    v = QVBoxLayout(w)
    v.setContentsMargins(16, 13, 16, 14)
    v.setSpacing(8)
    return w, v


def stylesheet(theme):
    c = PALETTES[theme]
    return f"""
QMainWindow, QDialog {{ background: {c['bg']}; color: {c['text']}; }}
QLabel {{ color: {c['text']}; }}
QLabel[uiRole="secondary"] {{ color: {c['subtle']}; }}
QLabel[uiRole="eyebrow"] {{ color: {c['accent']}; font-size: 9pt; font-weight: 650; }}
QLabel[uiRole="heading"] {{ font-size: 27px; font-weight: 750; }}
QLabel[uiRole="prompter"] {{ background: {c['raised']}; color: {c['text']}; border-left: 2px solid {c['accent']};
    padding: 9px 11px; font-size: 16px; font-weight: 650; }}
QLabel[uiRole="section"] {{ font-size: 14px; font-weight: 700; }}
QLabel[uiRole="state"] {{ background: transparent; border: 1px solid {c['line']};
    border-radius: 2px; padding: 4px 10px; color: {c['subtle']}; font-weight: 650; }}
QLabel[uiRole="state"][tone="running"] {{ color: {c['mint']}; }}
QLabel[uiRole="state"][tone="warning"] {{ color: {c['amber']}; }}
QLabel[uiRole="chip"] {{ background: {c['raised']}; color: {c['subtle']};
    border-radius: 2px; padding: 5px 8px; font-size: 9.75pt; }}
QLabel[uiRole="badge"] {{ color: {c['accent']}; font-weight: 700; font-size: 9.75pt; }}
QLabel[uiRole="caption"] {{ color: {c['dim']}; font-size: 9.75pt; }}
QWidget[uiRole="card"] {{ background: {c['surface']}; border-radius: 3px; border: 1px solid {c['line']}; }}
QWidget[uiRole="monitor"] {{ background: {c['surface']}; border: 1px solid {c['line']};
    border-left: 2px solid {c['line']}; border-radius: 3px; }}
QWidget[uiRole="monitor"][live="true"] {{ border-left-color: {c['accent']}; }}
QWidget[uiRole="settingsRail"] {{ background: {c['surface']}; border: 1px solid {c['line']}; }}
QPushButton[uiRole="settingsNav"] {{ background: transparent; border-color: transparent;
    border-left: 2px solid transparent; padding: 7px 8px; text-align: left; }}
QPushButton[uiRole="settingsNav"]:hover, QPushButton[uiRole="settingsNav"]:focus {{
    border-color: {c['line']}; background: {c['raised']}; }}
QPushButton[uiRole="settingsNav"]:checked {{ background: {c['active']}; color: {c['accent']};
    border-left-color: {c['accent']}; font-weight: 700; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 0 0 0 3px; }}
QScrollBar::handle:vertical {{ background: {c['line']}; border-radius: 2px; min-height: 26px; }}
QScrollBar::handle:vertical:hover {{ background: {c['dim']}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QWidget[uiRole="hairline"] {{ background: {c['line']}; }}
QLabel[uiRole="meterMark"], QLabel[uiRole="clock"] {{ color: {c['dim']}; font-size: 9pt; }}
QPushButton, QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{
    background: {c['raised']}; color: {c['text']}; border: 1px solid {c['line']};
    border-radius: 3px; padding: 5px 10px; min-height: 19px;
}}
QPushButton:hover, QComboBox:hover {{ border-color: {c['accent']}; }}
QPushButton:focus, QComboBox:focus, QLineEdit:focus {{ border-color: {c['focus']}; }}
QPushButton:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{ color: {c['disabled']}; }}
QPushButton[uiRole="primary"] {{ background: {c['primary']}; color: {c['primary_text']}; border-color: {c['primary']}; font-weight: 700; }}
QPushButton[uiRole="primary"]:hover {{ background: {c['hover']}; border-color: {c['hover']}; }}
QPushButton[uiRole="primary"]:focus {{ border-color: {c['focus']}; }}
QPushButton[uiRole="primary"][live="true"] {{ background: {c['active']}; color: {c['accent']}; border-color: {c['accent']}; }}
QPushButton[uiRole="primary"][live="true"]:hover {{ border-color: {c['focus']}; }}
QPushButton[uiRole="primary"]:disabled {{ background: {c['raised']}; color: {c['disabled']}; border-color: {c['line']}; }}
QPushButton[uiRole="segment"]:checked {{ background: {c['active']}; color: {c['accent']}; border-color: {c['accent']}; font-weight: 700; }}
QComboBox {{ padding-right: 26px; }}
QComboBox::drop-down {{ width: 25px; border: 0; }}
QComboBox::down-arrow {{ image: none; }}
QComboBox QAbstractItemView {{ color: {c['text']}; background: {c['surface']};
    border: 1px solid {c['line']}; selection-background-color: {c['active']}; selection-color: {c['text']}; }}
QProgressBar {{ background: {c['raised']}; color: {c['text']}; text-align: center;
    border: 1px solid {c['line']}; border-radius: 2px; }}
QProgressBar::chunk {{ background: {c['accent']}; border-radius: 1px; }}
QProgressBar[uiRole="processed"]::chunk {{ background: {c['mint']}; }}
"""


def rule():
    w = role(QWidget(), "hairline")
    w.setFixedHeight(1)
    return w


class Select(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        from PySide6.QtWidgets import QApplication
        c = PALETTES[getattr(QApplication.instance(), "_vox_theme", "light")]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(c["subtle"] if self.isEnabled() else c["disabled"]))
        x, y = self.width()-13, self.height()//2
        p.drawPolygon(QPolygon([QPoint(x-4,y-2), QPoint(x+4,y-2), QPoint(x,y+2)]))
        p.end()


class SignalMark(QWidget):
    """Three conductors, not a vendor logo."""
    def __init__(self):
        super().__init__()
        self.setFixedSize(33, 30)

    def paintEvent(self, event):
        from PySide6.QtWidgets import QApplication
        c = PALETTES[getattr(QApplication.instance(), "_vox_theme", "light")]
        p = QPainter(self)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(c["accent"]))
        p.drawRect(2, 11, 5, 9)
        p.drawRect(10, 5, 5, 20)
        p.drawRect(18, 8, 5, 15)
        p.drawRect(26, 12, 5, 7)
        p.end()


class SignalMeter(QProgressBar):
    """dB-based segments that don't rely on color to indicate level."""
    def __init__(self, processed=False):
        super().__init__()
        self.processed = processed
        self.setFixedHeight(11)
        self.setRange(0, 100)
        self.setTextVisible(False)

    def paintEvent(self, event):
        from PySide6.QtWidgets import QApplication
        c = PALETTES[getattr(QApplication.instance(), "_vox_theme", "light")]
        p = QPainter(self)
        slots = 32
        active = max(0, int(self.value() * slots / 100))
        for i in range(slots):
            l, r = round(i*self.width()/slots), round((i+1)*self.width()/slots)
            if i >= active:
                color = c["line"]
            elif i >= slots - 3:
                color = c["amber"]
            else:
                color = c["mint"] if self.processed else c["raw"]
            p.fillRect(l, 0, max(1,r-l-2), self.height(), QColor(color))
        p.end()


class Waveform(QWidget):
    """Paint a decimated amplitude envelope; audio remains unchanged."""
    WIDTH = 112

    def __init__(self):
        super().__init__()
        self.wave = None
        self.position = 0.0
        self.setMinimumHeight(76)
        self.setAccessibleName("테스트 음성 파형")

    def set_audio(self, current, reference_peak=1.0):
        if current is None or not len(current):
            self.wave = None
        else:
            x = np.abs(np.asarray(current))
            step = max(1, (len(x) + self.WIDTH - 1) // self.WIDTH)
            peak = np.maximum.reduceat(x, np.arange(0, len(x), step))
            self.wave = np.clip(peak / max(reference_peak, .001), 0, 1)
        self.update()

    def set_position(self, pos):
        self.position = max(0.0, min(float(pos), 1.0))
        self.update()

    def paintEvent(self, event):
        from PySide6.QtWidgets import QApplication
        theme = getattr(QApplication.instance(), "_vox_theme", "light")
        c = PALETTES[theme]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(c["plot"]))
        p.drawRect(self.rect())
        width, mid = self.width()-26, self.height()//2
        p.setPen(QPen(QColor(c["line"]), 1))
        for fraction in (.25, .5, .75):
            x = round(13 + width * fraction)
            p.drawLine(x, 8, x, self.height()-8)
        p.drawLine(13, mid, self.width()-13, mid)
        if self.wave is None:
            p.setPen(QColor(c["subtle"]))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "테스트를 시작하면 파형이 표시돼요")
        else:
            advance = width / len(self.wave)
            for i, peak in enumerate(self.wave):
                x = round(13 + i * advance)
                size = max(1, round(peak * (mid - 8)))
                pen = QPen(QColor(c["accent"] if i / len(self.wave) <= self.position else c["dim"]))
                pen.setWidth(max(1, round(advance * .55)))
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(pen)
                p.drawLine(x, mid-size, x, mid+size)
            x = round(13 + width * self.position)
            p.setPen(QPen(QColor(c["mint"]), 2))
            p.drawLine(x, 8, x, self.height()-8)
        p.end()
