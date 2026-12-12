"""Compact local VoxLock desktop utility. Engine operations are asynchronous."""
from __future__ import annotations

import argparse
import ctypes
import os
from dataclasses import asdict, replace
from pathlib import Path
from random import randrange
import re
import sys
import threading
import time

import numpy as np
from PySide6.QtCore import QAbstractNativeEventFilter, QEvent, QLockFile, QObject, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QFont, QFontDatabase, QIcon, QKeySequence, QPalette, QShortcut
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
    QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMainWindow,
    QMenu, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSpinBox, QStackedWidget, QStyleFactory,
    QSystemTrayIcon, QVBoxLayout, QWidget,
)
import soxr

from .audio_debug import AudioDebugLog
from . import engine as api
from . import vac, visual
from . import native48
from .model_store import Cancelled, DeepFilterStore, ModelStore
from .profiles import TARGET_SECONDS, ProfileStore, load_audio, mono16, validate_voice, write_wav
from .settings import Settings, data_dir, set_startup, startup_state

PRESET_NAMES = {"low": "저지연", "balanced": "균형", "strong": "강력한 분리", "custom": "사용자 설정"}
VIRTUAL = api.VIRTUAL_DEVICE
_48K = 48_000
SOUND_FILES = "오디오 (*.wav *.flac *.mp3 *.ogg *.aiff *.aif);;모든 파일 (*)"
HOTKEY_ID = 0x32B1
VOICE_LINES = (
    "나 준비됐어. 잠깐만 설정 좀 보고 올게. 다 준비되면 같이 시작하자.",
    "지금 소리 잘 들려? 내 목소리 너무 크면 말해 줘. 잠깐 볼륨 좀 맞출게.",
    "잠깐만 기다려 줘. 아직 화면이 안 넘어갔어. 나 들어가면 바로 알려 줄게.",
    "이번 건 내가 해 볼게. 안 되면 다시 해 보자. 끝나고 한 판 더 할래?",
    "나 여기 있어. 뭐부터 하면 되는지 알려 줘. 천천히 해도 괜찮아.",
    "방금 뭐라고 했어? 소리가 잠깐 끊겼어. 다시 한 번만 말해 줄래?",
)
HELP = (
    "VoxDesk 입력은 실제 마이크, 출력은 Line Out (Virtual Cable 1)을 선택하세요. "
    "Discord·게임의 입력은 Line 1 (Virtual Audio Cable), 출력은 평소 쓰는 헤드폰을 선택하세요. "
    "드라이버 설치 뒤 Windows 기본 재생이 헤드폰인지 확인하세요. "
    "분리를 켜기 전까지 마이크는 송출되지 않아요."
)


class Worker(QObject):
    done = Signal(object, object, object)

    def __init__(self, handler, parent=None):
        super().__init__(parent)
        self.done.connect(handler, Qt.ConnectionType.QueuedConnection)

    def run(self, code, func):
        def execute():
            try:
                value = func()
            except Exception as exc:
                result = (code, None, exc)
            else:
                result = (code, value, None)
            try:
                self.done.emit(*result)
            except RuntimeError:
                from shiboken6 import isValid
                if isValid(self):
                    raise
        thread = threading.Thread(target=execute, daemon=True, name=f"voxdesk-{code}")
        thread.start()
        return thread


def title(text: str) -> QLabel:
    out = QLabel(text)
    return visual.role(out, "heading")


def muted(text: str) -> QLabel:
    out = QLabel(text)
    out.setWordWrap(True)
    return visual.role(out, "secondary")


def show_hint(label, message):
    if label.text() != message:
        label.setText(message)
    if label.isHidden() == bool(message):
        label.setVisible(bool(message))


def file_available(path):
    try:
        return path is not None and path.is_file()
    except OSError:
        return False


def say_error(parent, exc):
    text = str(exc) or type(exc).__name__
    QMessageBox.warning(parent, "확인 필요", text)


def add_combo(combo, entries, key=None) -> None:
    with QSignalBlocker(combo):
        combo.clear()
        for label, value in entries:
            combo.addItem(label, value)
        index = combo.findData(key)
        if index >= 0:
            combo.setCurrentIndex(index)


def load_ui_font(app):
    """Register the bundled Pretendard faces for this process, not Windows."""
    if getattr(app, "_vox_font_loaded", False):
        return True
    root = Path(__file__).resolve().parent / "assets" / "fonts"
    faces = ("Regular", "SemiBold", "Bold")
    paths = [root / f"Pretendard-{face}.otf" for face in faces]
    if not all(path.is_file() for path in paths):
        return False
    loaded = []
    for path in paths:
        font_id = QFontDatabase.addApplicationFont(str(path))
        if font_id < 0 or "Pretendard" not in QFontDatabase.applicationFontFamilies(font_id):
            if font_id >= 0:
                QFontDatabase.removeApplicationFont(font_id)
            for prior in loaded:
                QFontDatabase.removeApplicationFont(prior)
            return False
        loaded.append(font_id)
    font = QFont(app.font())
    if font.pointSizeF() > 0:
        font.setPointSizeF(max(font.pointSizeF(), 10.5))
    elif font.pixelSize() > 0:
        font.setPixelSize(max(font.pixelSize(), 14))
    font.setFamily("Pretendard")
    font.setStyleName("")
    font.setWeight(QFont.Weight.Normal)
    app.setFont(font)
    app._vox_font_loaded = True
    return True


def apply_theme(app, name):
    if not hasattr(app, "_vox_original_palette"):
        app._vox_original_palette = QPalette(app.palette())
    if name == "system":
        name = "dark" if app._vox_original_palette.color(QPalette.ColorRole.Window).lightness() < 128 else "light"
    app._vox_theme = name
    p = QPalette()
    roles = p.ColorRole
    if name == "dark":
        colors = dict(Window="#202226", WindowText="#eaedf0", Base="#17191c",
                      AlternateBase="#2b3035", Text="#eaedf0", Button="#30353b",
                      ButtonText="#eaedf0", Highlight="#356bc1", HighlightedText="#ffffff",
                      ToolTipBase="#eeeef2", ToolTipText="#15171b", Mid="#bdbdb9", Link=visual.PALETTES["dark"]["accent"])
        for attr, color in colors.items():
            p.setColor(getattr(roles, attr), QColor(color))
        p.setColor(p.ColorGroup.Disabled, roles.ButtonText, QColor("#979da4"))
        p.setColor(p.ColorGroup.Disabled, roles.Text, QColor("#979da4"))
        p.setColor(p.ColorGroup.Disabled, roles.WindowText, QColor("#979da4"))
    else:
        p.setColor(roles.Window, QColor("#f4f6f8"))
        p.setColor(roles.WindowText, QColor("#20232a"))
        p.setColor(roles.Text, QColor("#181b20"))
        p.setColor(roles.Highlight, QColor("#2458ad"))
        p.setColor(roles.Mid, QColor("#5d6470"))
        p.setColor(roles.Link, QColor(visual.PALETTES["light"]["accent"]))
    app.setPalette(p)
    app.setStyleSheet(visual.stylesheet(name))


def app_icon() -> QIcon:
    return QIcon(str(Path(__file__).with_name("assets") / "icons" / "voxdesk.ico"))


def endpoint_keys(device_list, *, legacy=False):
    """A saved key never silently turns into a different soundcard ID."""
    seen = {}
    result = {}
    for d in device_list:
        start = f"{d.api}\x1f{d.name}\x1f{d.inputs}:{d.outputs}"
        serial = seen.get(start, 0)
        seen[start] = serial + 1
        if d.endpoint_id and not legacy:
            result["endpoint:" + d.endpoint_id] = d
            continue
        result[f"{start}\x1f{serial}"] = d
    return result


def record_input(device, duration, cancelled, *, output_rate=api.MODEL_RATE):
    sd = api._sd()
    if not 3 <= duration <= 30:
        raise ValueError("녹음 시간은 3~30초여야 합니다.")
    info = sd.query_devices(device.index)
    if device.endpoint_id and not any(d.index == device.index and d.endpoint_id == device.endpoint_id
                                      for d in api.devices()):
        raise RuntimeError("녹음 장치가 바뀌었어요. 장치를 새로고침해 주세요.")
    if info['name'] != device.name or VIRTUAL.search(info['name']):
        raise RuntimeError('녹음 장치가 바뀌었어요. 장치를 새로고침해 주세요.')
    rate = float(device.rate or _48K)
    buffers = []
    remaining = round(rate * duration)
    frames_read = 0
    last_error = None
    timeout = time.monotonic() + duration + 8
    channels = 2 if device.inputs == 2 else 1
    with sd.InputStream(device=device.index, channels=channels, samplerate=rate,
                        blocksize=max(160, int(rate * 0.02)), dtype="float32") as stream:
        while remaining > 0 and not cancelled.is_set() and time.monotonic() < timeout:
            frames = min(remaining, max(160, int(rate * 0.02)))
            data, overflowed = stream.read(frames)
            if overflowed:
                last_error = "마이크 녹음이 끊겼어요. 다른 녹음 앱을 닫고 다시 시도하세요."
            buffers.append(data.mean(axis=1) if channels == 2 else data[:, 0].copy())
            frames_read += len(data)
            remaining -= len(data)
    if cancelled.is_set():
        raise RuntimeError("녹음을 취소했어요.")
    if last_error:
        raise RuntimeError(last_error)
    if not buffers or frames_read < rate * 3:
        raise RuntimeError("마이크에서 충분한 소리를 읽지 못했어요.")
    x = np.concatenate(buffers)
    if output_rate == api.MODEL_RATE:
        return mono16(x, rate)
    if output_rate != api.RATE or not np.isfinite(x).all():
        raise ValueError("유효하지 않은 테스트 오디오입니다.")
    return soxr.resample(x, rate, output_rate) if rate != output_rate else x


class Playback:
    """Independent preview playback. Never dispatches to the live output endpoint."""
    stream_lock = threading.Lock()

    def __init__(self):
        self.epoch = 0
        self.lock = threading.Lock()
        self.take = 1
        self.position = 0.0

    def choose(self, take):
        with self.lock:
            self.take = int(take)

    def stop(self):
        with self.lock:
            self.epoch += 1

    def prepare(self, audio, rate, endpoint, forbidden=None, *, processed=None):
        if endpoint is None or VIRTUAL.search(endpoint.name) or endpoint.index == forbidden:
            raise ValueError("CABLE이 아닌 실제 헤드폰/스피커를 선택하세요.")
        with self.lock:
            self.epoch += 1
            epoch = self.epoch
            self.position = 0.0

        def play():
            sd = api._sd()
            device_rate = float(endpoint.rate or _48K)
            def convert(item):
                x = np.ascontiguousarray(item, dtype=np.float32)
                return soxr.resample(x, rate, device_rate, quality="HQ") if rate != device_rate else x
            x = convert(audio)
            clips = (x,) if processed is None else (x, convert(processed))
            length = min(map(len, clips))
            # Avoid a stale PortAudio index reaching another endpoint after a hotplug.
            info = sd.query_devices(endpoint.index)
            if info["name"] != endpoint.name or VIRTUAL.search(info["name"]):
                raise RuntimeError("재생 장치가 바뀌었어요. 장치를 새로고침해 주세요.")
            chunk = max(160, int(device_rate * 0.025))
            channels = min(int(endpoint.outputs), 2)
            with self.lock:
                if epoch != self.epoch:
                    return
            with sd.OutputStream(device=endpoint.index, channels=channels, samplerate=device_rate,
                                 dtype="float32", blocksize=chunk) as stream:
                previous = None
                for start in range(0, length, chunk):
                    end = min(start + chunk, length)
                    with self.lock:
                        if epoch != self.epoch:
                            stream.abort()
                            return
                        take = self.take if processed is not None else 0
                    frame = clips[take][start:end]
                    if previous is not None and previous != take:
                        n = min(len(frame), max(1, int(device_rate * .006)))
                        fade = np.linspace(0, 1, n, dtype=np.float32)
                        frame = frame.copy()
                        frame[:n] = clips[previous][start:start+n] * (1-fade) + frame[:n] * fade
                    previous = take
                    stream.write(np.repeat(frame[:, None], channels, axis=1))
                    with self.lock:
                        if epoch == self.epoch:
                            self.position = end / max(1, length)
        def play_when_available():
            with self.stream_lock:
                play()
        return play_when_available


class Preferences(QObject):
    def __init__(self, window, dialog):
        super().__init__(dialog)
        self.dialog = dialog
        self.window = window
        self.dark = visual.Select()
        add_combo(self.dark, [("시스템", "system"), ("라이트", "light"), ("다크", "dark")],
                  window.settings.theme)
        self.preset_select = visual.Select()
        self.preset_select.setAccessibleName("음성 처리 프리셋")
        add_combo(self.preset_select, [(name, key) for key, name in PRESET_NAMES.items()])
        self.startup = QCheckBox("Windows 시작 시 트레이에서 실행")
        self.startup.setEnabled(sys.platform == "win32")
        self.startup.setChecked(startup_state())
        self.startup_initial = self.startup.isChecked()
        self.reset_all = False
        self.dev = visual.Select()
        self.threads = QSpinBox()
        self.threads.setRange(1, 8)
        self.chunk = visual.Select()
        add_combo(self.chunk, [(f"{i} ms", i) for i in (8, 16, 24, 32, 40, 48)])
        self.buffer = QSpinBox()
        self.buffer.setRange(0, 60)
        self.buffer.setSingleStep(1)
        self.buffer.setToolTip("8 ms 청크에서는 최대 5 ms로 시작하고 짧은 출력 부족 시 설정값까지 늘려요.")
        self.buffer.setSuffix(" ms")
        self.input_gain = QDoubleSpinBox()
        self.output_gain = QDoubleSpinBox()
        for gain in (self.input_gain, self.output_gain):
            gain.setRange(-24, 18)
            gain.setSingleStep(1)
            gain.setSuffix(" dB")
            gain.setDecimals(1)
        self.denoise = QCheckBox("마이크 소음 먼저 억제 (DeepFilterNet3)")
        self.denoise.setToolTip("마이크 입력의 잡음을 먼저 줄이고 VoxLock으로 내 목소리를 분리해요. 박수처럼 짧은 소리는 남을 수 있어요.")
        self.clarity = QCheckBox("음성 선명도 보정")
        self.clarity.setToolTip("비교 샘플 05: 입력·출력 필터를 바꿔 자음 대역을 덜 깎습니다. 끄면 기존 필터를 사용합니다.")
        self.prewarm = QCheckBox("등록 화자로 모델 미리 준비 (짧은 첫 소리가 작아질 수 있음)")
        self.short_output_period = QCheckBox("짧은 VAC 출력 주기")
        self.low_latency_denoise = QCheckBox("저지연 음성 분리")
        self.low_latency_denoise.setToolTip("마이크 소음 억제, 8 ms 청크에서 적용해요. 선택한 DeepFilterNet3로 소음을 줄인 뒤, 계산이 끝난 음성을 일찍 합성해요.")
        self.short_output_period.setToolTip("VAC WDM-KS에 5 ms 출력 지연을 요청합니다. 끄면 10 ms를 요청합니다.")
        self.short_output_period.setVisible(sys.platform == "win32")
        self.advanced_widgets = (self.dev, self.threads, self.chunk, self.buffer,
                                 self.input_gain, self.output_gain, self.denoise, self.clarity, self.prewarm,
                                 self.short_output_period, self.low_latency_denoise)
        self.general = QWidget()
        self.processing = QWidget()
        general = QVBoxLayout(self.general)
        general.setContentsMargins(0, 0, 0, 0)
        appearance, av = visual.card()
        av.addWidget(visual.label("화면 및 시작", "section"))
        appearance_form = QFormLayout()
        appearance_form.addRow("테마", self.dark)
        av.addLayout(appearance_form)
        av.addWidget(self.startup)
        if os.environ.get("VOXDESK_LOCAL_PREVIEW"):
            self.startup.hide()
        debug = QCheckBox("오디오 디버그 로그 기록")
        debug.setChecked(window.debug_action.isChecked())
        debug.toggled.connect(window.debug_action.setChecked)
        window.debug_action.toggled.connect(debug.setChecked)
        av.addWidget(debug)
        logs = QPushButton("로그 폴더 열기")
        logs.clicked.connect(window.open_audio_logs)
        av.addWidget(logs, 0, Qt.AlignmentFlag.AlignLeft)
        general.addWidget(appearance)
        shortcuts, sv = visual.card()
        sv.addWidget(visual.label("단축키", "section"))
        sv.addWidget(muted("Ctrl + Alt + F9 · 음성 분리 켜기 / 끄기"))
        general.addWidget(shortcuts)
        reset, rv = visual.card()
        rv.addWidget(visual.label("기본값으로 되돌리기", "section"))
        rv.addWidget(muted("테마, 자동 실행, 프리셋을 기본값으로 되돌립니다. 다운로드한 모델과 음성 프로필은 그대로예요."))
        reset_btn = QPushButton("설정 초기화")
        reset_btn.clicked.connect(self.reset)
        rv.addWidget(reset_btn, 0, Qt.AlignmentFlag.AlignLeft)
        general.addWidget(reset)
        general.addStretch()
        processing = QVBoxLayout(self.processing)
        processing.setContentsMargins(0, 0, 0, 0)
        engine, ev = visual.card()
        self.tuning_start = engine
        ev.addWidget(visual.label("추론 엔진", "section"))
        preset_row = QHBoxLayout()
        preset_row.setSpacing(9)
        preset_label = QLabel("프리셋")
        preset_label.setBuddy(self.preset_select)
        self.preset_select.setMinimumWidth(144)
        preset_row.addWidget(preset_label)
        preset_row.addWidget(self.preset_select)
        preset_row.addStretch()
        ev.addLayout(preset_row)
        self.preset_summary = muted("")
        ev.addWidget(self.preset_summary)
        ev.addWidget(visual.rule())
        self.tuning_hint = muted("옵션을 바꾸려면 ‘사용자 설정’을 선택하세요.")
        ev.addWidget(self.tuning_hint)
        ev.addLayout(self.control_grid([
            ("추론 장치", self.dev), ("CPU 스레드", self.threads),
            ("추론 청크", self.chunk), ("추가 버퍼", self.buffer),
        ]))
        ev.addWidget(muted("Auto는 CPU를 사용해요. 분리가 끊기면 CPU 또는 균형 프리셋으로 돌아오세요."))
        ev.addWidget(self.short_output_period)
        ev.addWidget(self.low_latency_denoise)
        processing.addWidget(engine)
        audio, au = visual.card()
        au.addWidget(visual.label("음량과 보정", "section"))
        au.addLayout(self.control_grid([
            ("입력 게인", self.input_gain), ("출력 게인", self.output_gain),
        ]))
        for widget in (self.clarity, self.denoise, self.prewarm):
            au.addWidget(widget)
        processing.addWidget(audio)
        self.audio_card = audio
        self.native_info = muted("48 kHz는 CPU로 처리합니다. 기본값은 INT8, 1스레드입니다.")
        processing.addWidget(self.native_info)
        processing.addStretch()
        self.reload()
        self.preset_select.currentIndexChanged.connect(self.preset_changed)
        for widget in (self.dark, self.startup, *self.advanced_widgets):
            if isinstance(widget, QComboBox):
                widget.currentIndexChanged.connect(dialog.sync)
            elif isinstance(widget, QCheckBox):
                widget.toggled.connect(dialog.sync)
            else:
                widget.valueChanged.connect(dialog.sync)

    @staticmethod
    def control_grid(entries):
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(6)
        for i, (label, widget) in enumerate(entries):
            field = QHBoxLayout()
            field.setSpacing(9)
            caption = QLabel(label)
            caption.setBuddy(widget)
            field.addWidget(caption)
            field.addWidget(widget, 1)
            grid.addLayout(field, i // 2, i % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        return grid

    def reload(self):
        choices = [("Auto", "auto"), ("CPU", "cpu")]
        if not self.window.is_native48:
            choices.append(("GPU (DirectML)" if self.window.gpu else "GPU (DirectML · 미감지)", "gpu"))
        add_combo(self.dev, choices, self.window.config().device)
        self.native_info.setVisible(self.window.is_native48)
        self.buffer.setToolTip("지정한 시간만큼 출력 버퍼를 확보해요." if self.window.is_native48 else
                               "8 ms 청크에서는 최대 5 ms로 시작하고 짧은 출력 부족 시 설정값까지 늘려요.")
        self.clarity.setToolTip("분리된 음성의 3~8 kHz 대역에서 최대 1.5 dB까지 높입니다." if self.window.is_native48 else
                                "입력·출력 필터를 바꿔 자음 대역을 덜 깎습니다.")
        self.reset_all = False
        self.dark.setCurrentIndex(self.dark.findData(self.window.settings.theme))
        self.startup.setChecked(startup_state())
        self.startup_initial = self.startup.isChecked()
        config = self.window.config()
        self.draft_preset = self.window.settings.active_preset
        saved = self.window.settings.active_options.get("custom")
        self.draft_custom = asdict(self.window.config("custom")) if isinstance(saved, dict) and saved else None
        self.preset_summary.setText(
            f"적용값  ·  모델 {config.precision.upper()}  ·  추론 청크 {config.chunk_ms} ms  ·  추가 버퍼 {config.buffer_ms} ms"
        )
        self.load_preset_fields(config)
        self.initial = self.snapshot()

    def load_preset_fields(self, config):
        with QSignalBlocker(self.preset_select):
            self.preset_select.setCurrentIndex(self.preset_select.findData(self.draft_preset))
        self.set_fields(config)
        editing = self.draft_preset == "custom"
        self.enable_fields(editing)
        self.tuning_hint.setText("아래 옵션을 바꾼 뒤 저장하면 사용자 설정에 반영돼요." if editing
                                 else "옵션을 바꾸려면 ‘사용자 설정’을 선택하세요.")

    def custom_values(self):
        if self.draft_preset == "custom":
            return {**(self.draft_custom or {}), **self.current_values()}
        return self.draft_custom

    def cable_default_changed(self):
        if not self.dirty():
            self.reload()
            return
        if self.reset_all:
            return
        # Keep pending edits to other fields. Saving this open form must not
        # write the old output preference back over the install result.
        if self.draft_custom is not None:
            self.draft_custom = {**self.draft_custom, "short_output_period": True}
        self.short_output_period.setChecked(True)
        previous = self.initial[-1]
        if isinstance(previous, dict):
            self.initial = (*self.initial[:-1], {**previous, "short_output_period": True})

    def preset_changed(self, *_):
        key = self.preset_select.currentData()
        previous = self.draft_preset
        if key == previous or key not in PRESET_NAMES:
            return
        if previous == "custom":
            self.draft_custom = self.custom_values()
        if key == "custom":
            if self.draft_custom is None:
                base = self.window.presets[previous] if self.reset_all else (
                    self.window.config(previous, include_legacy=True))
                self.draft_custom = asdict(base)
            config = replace(self.window.presets["balanced"], **self.draft_custom)
        else:
            config = self.window.presets[key] if self.reset_all else self.window.config(key)
        self.draft_preset = key
        self.load_preset_fields(config)
        self.dialog.sync()

    def snapshot(self):
        return (self.dark.currentData(), self.startup.isChecked(), self.draft_preset,
                self.reset_all, self.custom_values())

    def dirty(self):
        return self.snapshot() != self.initial

    def set_fields(self, config):
        for combo, data in ((self.dev, config.device), (self.chunk, config.chunk_ms)):
            pos = combo.findData(data)
            if pos >= 0:
                combo.setCurrentIndex(pos)
        self.threads.setValue(config.threads)
        self.buffer.setValue(config.buffer_ms)
        self.input_gain.setValue(config.input_gain_db)
        self.output_gain.setValue(config.output_gain_db)
        self.denoise.setChecked(config.denoise)
        self.clarity.setChecked(config.clarity)
        self.prewarm.setChecked(config.prewarm)
        self.short_output_period.setChecked(config.short_output_period)
        self.low_latency_denoise.setChecked(config.low_latency_denoise)

    def enable_fields(self, on):
        for w in getattr(self, "advanced_widgets", ()):
            w.setEnabled(on)

    def reset(self):
        self.reset_all = True
        self.draft_preset = "balanced"
        self.draft_custom = None
        self.load_preset_fields(self.window.presets["balanced"])
        self.dark.setCurrentIndex(self.dark.findData("system"))
        self.startup.setChecked(False)
        self.dialog.sync()

    def current_values(self):
        return dict(device=self.dev.currentData(),
                   threads=self.threads.value(), chunk_ms=self.chunk.currentData(),
                   buffer_ms=self.buffer.value(), input_gain_db=self.input_gain.value(),
                   output_gain_db=self.output_gain.value(), denoise=self.denoise.isChecked(),
                   prewarm=self.prewarm.isChecked(), clarity=self.clarity.isChecked(),
                   short_output_period=self.short_output_period.isChecked(),
                   low_latency_denoise=self.low_latency_denoise.isChecked())

    def apply(self):
        if self.window.model_online:
            return
        cfg = self.custom_values()
        try:
            if not os.environ.get("VOXDESK_LOCAL_PREVIEW") and self.startup.isChecked() != self.startup_initial:
                set_startup(self.startup.isChecked())
            old = self.window.settings
            overrides = {} if self.reset_all else dict(old.active_options)
            if cfg is not None:
                overrides["custom"] = cfg
            updated = replace(old.processing(preset=self.draft_preset, advanced=overrides), theme=self.dark.currentData())
            updated.save(self.window.settings_path)
        except (OSError, ValueError) as exc:
            say_error(self.dialog, exc)
            return
        self.window.settings = updated
        with QSignalBlocker(self.window.preset):
            self.window.preset.setCurrentIndex(self.window.preset.findData(updated.active_preset))
        apply_theme(QApplication.instance(), updated.theme)
        self.window.refresh_preset_hint()
        self.reload()
        self.dialog.setup.select_effective()
        self.window.check_models()
        self.window.refresh_model_panel()


class ProfilesPage(QWidget):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.store = window.profiles
        self.changed = False
        self.recording = False
        self.profile = visual.Select()
        self.profile.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.info = muted("")
        self.worker = Worker(self.result, self)
        self.cancel = threading.Event()
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.preview = Playback()
        self.preview_out = visual.Select()
        add_combo(self.preview_out, window.preview_options())
        self.profile.currentIndexChanged.connect(self.profile_changed)
        self.preview_out.currentIndexChanged.connect(self.sample_changed)
        self.new = QPushButton("새 프로필")
        self.rename = QPushButton("이름 변경")
        self.remove = QPushButton("프로필 삭제")
        self.use_profile = visual.role(QPushButton("이 프로필 사용"), "primary")
        self.new.clicked.connect(self.make_profile)
        self.rename.clicked.connect(self.rename_profile)
        self.remove.clicked.connect(self.remove_profile)
        self.use_profile.clicked.connect(self.activate_profile)
        self.import_ = QPushButton("파일 불러오기")
        self.record = visual.role(QPushButton(f"{TARGET_SECONDS}초 녹음"), "primary")
        self.stop_record = QPushButton("녹음 취소")
        self.next_line = QPushButton("다른 대사")
        self.next_line.clicked.connect(self.recommend_line)
        self.line_index = randrange(len(VOICE_LINES))
        self.line = visual.role(muted(VOICE_LINES[self.line_index]), "prompter")
        self.line.setTextFormat(Qt.TextFormat.PlainText)
        self.mic_hint = muted("")
        self.progress = QProgressBar()
        self.progress.setAccessibleName("음성 샘플 녹음 진행")
        self.progress.setRange(0, TARGET_SECONDS * 10)
        self.progress.setTextVisible(False)
        self.progress.hide()
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.record_tick)
        self.record_phase = ""
        self.device = None
        self.deadline = 0.0
        self.edit_voice = QPushButton("음성 교체")
        self.edit_voice.clicked.connect(self.toggle_replacement)
        self.replacing = False
        self.pending_voice = None
        self.cancel_replace = QPushButton("교체 취소")
        self.cancel_replace.clicked.connect(self.cancel_replacement)
        self.apply_voice = visual.role(QPushButton("새 음성으로 교체"), "primary")
        self.apply_voice.clicked.connect(self.apply_replacement)
        self.play = QPushButton("미리 듣기")
        self.cancel_play = QPushButton("재생 정지")
        self.import_.clicked.connect(self.import_take)
        self.record.clicked.connect(self.record_take)
        self.stop_record.clicked.connect(self.cancel_capture)
        self.play.clicked.connect(self.play_take)
        self.cancel_play.clicked.connect(self.preview.stop)

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        identity, iv = visual.card()
        step_one = QHBoxLayout()
        self.profile_title = visual.label(f"01  프로필 · {self.store.rate // 1000} kHz", "section")
        step_one.addWidget(self.profile_title)
        step_one.addStretch()
        self.profile_state = visual.label("", "badge")
        step_one.addWidget(self.profile_state)
        iv.addLayout(step_one)
        self.native_hint = muted("48 kHz로 새로 녹음하거나 48 kHz 이상의 파일을 가져오세요. 16 kHz 프로필은 따로 보관돼요.")
        self.native_hint.setVisible(window.is_native48)
        iv.addWidget(self.native_hint)
        iv.addLayout(self.button_row(self.profile, self.new, expand_first=True))
        iv.addLayout(self.button_row(self.rename, self.remove))
        v.addWidget(identity)

        record, rv = visual.card()
        self.record_card = record
        step_two = QHBoxLayout()
        self.record_title = visual.label("02  목소리 등록", "section")
        step_two.addWidget(self.record_title)
        step_two.addStretch()
        step_two.addWidget(self.next_line)
        rv.addLayout(step_two)
        rv.addWidget(self.line)
        rv.addWidget(muted("추천 대사는 예시예요. 조용한 곳에서 평소 게임 톤으로 혼자 읽거나 말하세요."))
        rv.addWidget(self.mic_hint)
        self.replacement_hint = muted("새 음성을 들어본 뒤 교체 여부를 결정할 수 있어요.")
        rv.addWidget(self.replacement_hint)
        rv.addLayout(self.button_row(self.record, self.stop_record, self.import_, self.cancel_replace))
        rv.addWidget(self.progress)
        rv.addWidget(self.status)
        v.addWidget(record)

        review, fv = visual.card()
        self.review_card = review
        fv.addWidget(visual.label("등록된 음성", "section"))
        self.review_state = muted("")
        self.review_state.setTextFormat(Qt.TextFormat.PlainText)
        fv.addWidget(self.review_state)
        self.new_voice_state = muted("")
        self.new_voice_state.setTextFormat(Qt.TextFormat.PlainText)
        fv.addWidget(self.new_voice_state)
        form = QFormLayout()
        form.addRow("재생 장치", self.preview_out)
        fv.addLayout(form)
        fv.addLayout(self.button_row(self.play, self.cancel_play, self.edit_voice))
        fv.addWidget(self.info)
        end = QHBoxLayout()
        end.addStretch()
        end.addWidget(self.use_profile)
        end.addWidget(self.apply_voice)
        fv.addLayout(end)
        v.addWidget(review)
        v.addStretch()
        self.refresh(window.active_profile)

    @staticmethod
    def button_row(*widgets, expand_first=False):
        row = QHBoxLayout()
        for i, widget in enumerate(widgets):
            row.addWidget(widget, 1 if expand_first and i == 0 else 0)
        if not expand_first:
            row.addStretch()
        return row

    def recommend_line(self):
        self.line_index = (self.line_index + 1) % len(VOICE_LINES)
        self.line.setText(VOICE_LINES[self.line_index])

    def toggle_busy(self, on):
        self.recording = on
        self.update_info()
        if not on and self.window.pending_refresh:
            self.window.notify_change()
        self.window.sync_settings()

    def switch_store(self):
        self.preview.stop()
        self.pending_voice = None
        self.status.clear()
        self.store = self.window.profiles
        self.profile_title.setText(f"01  프로필 · {self.store.rate // 1000} kHz")
        self.native_hint.setVisible(self.window.is_native48)
        self.refresh(self.window.active_profile)

    def refresh(self, key=None):
        if key is None:
            key = self.profile.currentData()
        add_combo(self.profile, [(p.name, p.key) for p in self.store.items] or [("프로필 없음", "")], key)
        self.replacing = False
        self.update_info()

    def profile_changed(self, *_):
        self.preview.stop()
        self.status.clear()
        self.replacing = False
        self.update_info()

    def sample_changed(self, *_):
        self.preview.stop()
        self.update_info()

    def show_voice_card(self, card):
        hub = self.window.settings_dialog
        if hub is not None:
            QTimer.singleShot(0, self, lambda: hub.pages["profiles"].ensureWidgetVisible(card))

    def toggle_replacement(self):
        if self.replacing:
            self.cancel_replacement()
        elif not self.recording:
            self.preview.stop()
            self.replacing = True
            self.status.clear()
            self.update_info()
            self.show_voice_card(self.record_card)

    def cancel_replacement(self):
        if not self.replacing:
            return
        self.replacing = False
        self.pending_voice = None
        self.preview.stop()
        if self.recording:
            self.cancel_capture()
        else:
            self.update_info()
            self.show_voice_card(self.review_card)

    def apply_replacement(self):
        if self.recording or self.pending_voice is None:
            return
        profile, label, data, _, _ = self.pending_voice
        if profile != self.profile.currentData():
            return
        self.preview.stop()
        try:
            self.store.replace_voice(profile, label, data)
        except (OSError, ValueError) as exc:
            say_error(self, exc)
            return
        self.pending_voice = None
        self.changed = True
        self.refresh(profile)
        self.show_voice_card(self.review_card)

    def update_info(self, *_):
        p = self.store.get(self.profile.currentData())
        t = p.takes[0] if p and p.takes else None
        pending = self.pending_voice
        can_enroll = t is None or (self.replacing and pending is None)
        idle = not self.recording
        active = bool(p and p.key == self.window.active_profile)
        dev = self.window.selected_input()
        self.profile_state.setText("메인에서 사용 중" if active else "편집 중" if p else "프로필 없음")
        self.mic_hint.setText("먼저 위에서 새 프로필을 만드세요." if p is None else
                              f"녹음 마이크: {dev.name}" if dev else
                              "녹음하려면 메인에서 마이크를 선택하세요. 파일은 바로 불러올 수 있어요.")
        can_choose_profile = idle and not self.replacing
        self.profile.setEnabled(can_choose_profile and p is not None)
        self.new.setEnabled(can_choose_profile)
        self.next_line.setEnabled(idle)
        for b in (self.rename, self.remove):
            b.setEnabled(can_choose_profile and p is not None)
        self.record_title.setText("02  목소리 교체" if t else "02  목소리 등록")
        self.record_card.setVisible(can_enroll)
        self.replacement_hint.setVisible(t is not None and self.replacing)
        self.cancel_replace.setVisible(self.replacing and pending is None)
        self.stop_record.setVisible(not self.replacing and self.record_phase in {"preparing", "capturing"})
        self.import_.setEnabled(idle and p is not None and can_enroll)
        self.use_profile.setText("사용 중인 프로필" if active else "이 프로필 사용")
        self.use_profile.setVisible(not self.replacing)
        self.use_profile.setEnabled(idle and bool(p and p.takes) and not active)
        self.record.setEnabled(idle and p is not None and dev is not None and can_enroll)
        self.stop_record.setEnabled(not self.cancel.is_set())
        self.preview_out.setEnabled(idle and self.preview_out.count() > 1)
        self.play.setEnabled(idle and t is not None and bool(self.preview_out.currentData()))
        self.cancel_play.setEnabled(idle and t is not None)
        self.edit_voice.setVisible(not self.replacing or pending is not None)
        self.edit_voice.setEnabled(idle and t is not None)
        self.edit_voice.setText("교체 취소" if pending else "음성 교체")
        self.apply_voice.setVisible(pending is not None)
        self.new_voice_state.setVisible(pending is not None)
        self.play.setText("새 음성 듣기" if pending else "미리 듣기")
        self.review_card.setVisible(t is not None)
        if t:
            self.review_state.setText(f"{'현재 음성: ' if pending else ''}{t.label} · {t.seconds:.1f}초")
            voiced, clip = t.voiced_fraction, t.clip_fraction
            if pending:
                _, label, data, voiced, clip = pending
                self.new_voice_state.setText(f"새 음성 (적용 전): {label} · {len(data) / self.store.rate:.1f}초")
            note = " · 입력이 너무 커서 소리가 찌그러졌을 수 있어요." if clip > .005 else ""
            self.info.setText(f"소리 감지 {voiced:.0%} · 클리핑 {clip:.1%}{note}")
        else:
            self.info.clear()

    def activate_profile(self):
        p = self.store.get(self.profile.currentData())
        if not self.recording and p and p.takes:
            self.preview.stop()
            self.window.refresh_profiles(p.key)
            self.status.setText("메인에서 이 프로필을 사용해요.")
            self.update_info()

    def make_profile(self):
        name, ok = QInputDialog.getText(self, "새 음성 프로필", "이름")
        if ok:
            try:
                key = self.store.create(name)
                self.changed = True
                self.refresh(key)
            except Exception as exc:
                say_error(self, exc)

    def rename_profile(self):
        p = self.store.get(self.profile.currentData())
        if not p:
            return
        name, ok = QInputDialog.getText(self, "이름 변경", "새 이름", text=p.name)
        if ok:
            try:
                self.store.rename(p.key, name)
                self.changed = True
                self.refresh(p.key)
            except Exception as exc:
                say_error(self, exc)

    def remove_profile(self):
        key = self.profile.currentData()
        if key and QMessageBox.question(self, "프로필 삭제", "이 프로필과 로컬 음성 파일을 삭제할까요?",
                                         QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                         QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
            try:
                self.preview.stop()
                self.store.remove(key)
                self.changed = True
                self.refresh()
            except Exception as exc:
                say_error(self, exc)

    def import_take(self):
        if not self.import_.isEnabled():
            return
        audio, _ = QFileDialog.getOpenFileName(self, "등록 음성 선택", filter=SOUND_FILES)
        if not audio:
            return
        path = Path(audio)
        self.preview.stop()
        self.cancel.clear()
        self.record_phase = "import"
        self.toggle_busy(True)
        self.status.setText("파일을 읽는 중…")
        self.worker.run(("import", self.profile.currentData(), path.stem), lambda: load_audio(path) if self.store.rate == api.MODEL_RATE else load_audio(path, rate=self.store.rate))

    def record_take(self):
        if not self.record.isEnabled():
            return
        dev = self.window.selected_input()
        if not dev:
            say_error(self, "메인 화면에서 실제 입력 마이크를 선택하세요.")
            return
        self.preview.stop()
        self.cancel.clear()
        if self.store.rate == api.RATE and dev.rate and dev.rate < api.RATE:
            self.status.setText("Windows에서 마이크 형식을 48 kHz로 설정한 뒤 새로고침하세요.")
            return
        self.device = dev
        self.record_phase = "preparing"
        self.deadline = time.monotonic() + 2
        self.progress.setValue(0)
        self.progress.show()
        self.toggle_busy(True)
        self.status.setText("녹음 시작까지 2초 · 대사를 확인하세요.")
        self.timer.start()

    def record_tick(self):
        remaining = self.deadline - time.monotonic()
        seconds = max(0, int(np.ceil(remaining)))
        if self.record_phase == "preparing":
            if seconds:
                self.status.setText(f"녹음 시작까지 {seconds}초 · 대사를 확인하세요.")
                return
            self.record_phase = "capturing"
            self.deadline = time.monotonic() + TARGET_SECONDS
            self.status.setText(f"녹음 중 · {TARGET_SECONDS}초 남음")
            dev, cancelled = self.device, self.cancel
            self.worker.run(("record", self.profile.currentData(), "마이크 녹음"),
                            lambda: record_input(dev, TARGET_SECONDS, cancelled) if self.store.rate == api.MODEL_RATE
                            else record_input(dev, TARGET_SECONDS, cancelled, output_rate=self.store.rate))
        elif self.record_phase == "capturing":
            self.progress.setValue(round((TARGET_SECONDS - max(0, remaining)) * 10))
            self.status.setText(f"녹음 중 · {seconds}초 남음" if seconds else "녹음을 저장하는 중…")

    def cancel_capture(self):
        self.cancel.set()
        self.timer.stop()
        if self.record_phase == "preparing":
            self.end_capture()
            self.status.setText("녹음을 취소했어요.")
        elif self.record_phase in {"capturing", "import"}:
            self.progress.hide()
            self.status.setText("취소하는 중…")
            self.update_info()

    def end_capture(self):
        self.timer.stop()
        self.progress.hide()
        self.record_phase = ""
        self.device = None
        self.toggle_busy(False)

    def play_take(self):
        try:
            x = self.pending_voice[2] if self.pending_voice else self.store.reference(self.profile.currentData())
            job = self.preview.prepare(x, self.store.rate, self.window.device_map.get(self.preview_out.currentData()),
                                       self.window.output_index())
            self.worker.run(("play", "", ""), job)
        except Exception as exc:
            say_error(self, exc)

    def result(self, key, data, error):
        typ, profile, label = key
        if typ == "play":
            if error:
                say_error(self, error)
            return
        self.end_capture()
        if self.cancel.is_set():
            self.status.setText("취소했어요.")
            return
        if error:
            self.status.setText(str(error))
            return
        try:
            if self.replacing:
                x, voiced, clip, _ = validate_voice(data, self.store.rate)
                self.pending_voice = (profile, label, x, voiced, clip)
                self.update_info()
            else:
                self.store.replace_voice(profile, label, data)
                self.changed = True
                self.status.clear()
                self.refresh(profile)
            self.show_voice_card(self.review_card)
        except Exception as exc:
            self.status.setText(str(exc))

    def stop_preview(self):
        self.cancel.set()
        self.preview.stop()


class TestDialog(QDialog):
    def __init__(self, window, mode):
        super().__init__(window)
        self.window = window
        self.mode = mode
        self.setWindowTitle("마이크 테스트" if mode == "mic" else "파일 테스트")
        self.setMinimumWidth(485)
        self.resize(515, 420 if mode == "mic" else 520)
        self.worker = Worker(self.result, self)
        self.preview = Playback()
        self.cancel = threading.Event()
        self.capture_timer = None
        self.raw = None
        self.clean = None
        self.sr = 16000
        self.busy = False
        self._live_test = False
        self.test_id = None
        self.live_mode = mode == "mic" and window.engine.status().get("state") == "running"
        self.epochs = 0
        self.mixture_path = None
        self.ref_path = None
        self.play_serial = 0
        self.play_timer = QTimer(self)
        self.play_timer.setInterval(60)
        self.play_timer.timeout.connect(self.update_time)
        self.wave_peak = 1.
        v = QVBoxLayout(self)
        v.setContentsMargins(18, 16, 18, 16)
        v.setSpacing(10)
        v.addWidget(visual.label("V O X D E S K   /   AUDIO TEST", "eyebrow"))
        v.addWidget(title("마이크 테스트" if mode == "mic" else "파일 테스트"))
        if self.mode == "file":
            info = "등록 프로필이나 단독 음성 파일을 기준으로, 섞인 녹음에서 그 사람만 분리해요."
            form = QFormLayout()
            self.ref_source = visual.Select()
            self.ref_source.setAccessibleName("레퍼런스")
            self.ref_source.setToolTip("이 테스트에만 적용돼요. 메인 음성 분리 프로필은 바뀌지 않아요.")
            self.ref_source.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            self.ref_source.setMinimumContentsLength(20)
            profiles = [(p.name, p.key) for p in window.profiles.items
                        if file_available(window.reference_path(p.key))]
            add_combo(self.ref_source, [("음성 파일 직접 선택", "")] + profiles,
                      window.profile.currentData())
            self.ref_source.setEnabled(bool(profiles))
            if not profiles:
                self.ref_source.setToolTip("등록된 음성 프로필이 없어요. 단독 음성 파일을 직접 선택하세요.")
            form.addRow("레퍼런스", self.ref_source)

            for label, hint, func in (
                ("단독 음성", "남길 사람의 단독 음성 파일 선택", self.choose_ref),
                ("혼합 음성", "분리할 녹음 파일 선택 (최대 5분)", self.choose_mix),
            ):
                field = QLineEdit()
                field.setReadOnly(True)
                field.setPlaceholderText(hint)
                field.setAccessibleName(label)
                row = QHBoxLayout()
                row.addWidget(field, 1)
                choose = QPushButton("선택")
                choose.setAccessibleName(f"{label} 파일 선택")
                choose.clicked.connect(func)
                row.addWidget(choose)
                form.addRow(label, row)
                if label == "단독 음성":
                    self.ref_display, self.ref_choose = field, choose
                    self.ref_form, self.ref_row = form, row
                else:
                    self.mix_display, self.mix_choose = field, choose
            self.ref_source.currentIndexChanged.connect(self.reset_result)
            v.addWidget(muted(info))
            v.addLayout(form)
        elif self.live_mode:
            v.addWidget(muted("10초간 실제 실시간 원본과 분리 출력을 비교해요. 테스트 중에도 CABLE 출력은 계속됩니다."
                              " 처음 지연 구간에는 분리 파일이 조용할 수 있어요."))
        else:
            v.addWidget(muted("10초 녹음 후 로컬 파일 분리로 비교해요. CABLE 없이도 테스트할 수 있고, 외부로 송출하지 않습니다."
                              " 실시간 출력 비교는 분리를 켠 뒤 실행하세요."))
        self.status = QLabel("준비")
        self.status.setWordWrap(True)
        visual.role(self.status, "secondary")
        self.go = visual.role(QPushButton("10초 녹음" if mode == "mic" else "분리 실행"), "primary")
        self.go.clicked.connect(self.start)
        self.run_hint = muted("")
        self.out = visual.Select()
        add_combo(self.out, window.preview_options())
        self.out.currentIndexChanged.connect(self.update_controls)
        self.out.setToolTip("원본과 분리 음성을 들을 실제 헤드폰이나 스피커예요. WAV 저장에는 필요 없어요.")
        self.play_hint = muted("")
        compare, self.compare_body = visual.card()
        heading = visual.label("원본 / 분리 비교", "section")
        self.compare_body.addWidget(heading)
        self.play_raw = visual.role(QPushButton("A  원본"), "segment")
        self.play_clean = visual.role(QPushButton("B  분리"), "segment")
        self.source_group = QButtonGroup(self)
        for number, button in enumerate((self.play_raw, self.play_clean)):
            button.setCheckable(True)
            self.source_group.addButton(button, number)
        self.play_clean.setChecked(True)
        self.source_group.idClicked.connect(self.choose_take)
        sources = QHBoxLayout()
        sources.addWidget(self.play_raw, 1)
        sources.addWidget(self.play_clean, 1)
        self.compare_body.addLayout(sources)
        self.waveform = visual.Waveform()
        self.compare_body.addWidget(self.waveform)
        self.play_btn = QPushButton("재생")
        self.play_btn.clicked.connect(self.play)
        self.stop_play = QPushButton("정지")
        self.stop_play.clicked.connect(self.stop_comparison)
        self.play_time = visual.label("00:00 / 00:00", "clock")
        controls = QHBoxLayout()
        for widget in (self.play_btn, self.stop_play):
            controls.addWidget(widget)
        controls.addStretch()
        controls.addWidget(self.play_time)
        self.compare_body.addSpacing(5)
        self.compare_body.addLayout(controls)
        self.save = QPushButton("분리 WAV 저장")
        self.save.clicked.connect(self.save_clean)
        self.close_btn = QPushButton("닫기")
        self.close_btn.clicked.connect(self.reject)
        v.addWidget(self.go)
        v.addWidget(self.run_hint)
        v.addWidget(self.status)
        v.addWidget(compare)
        output = QFormLayout()
        output.addRow("재생 장치", self.out)
        v.addLayout(output)
        v.addWidget(self.play_hint)
        end = QHBoxLayout()
        end.addWidget(self.save)
        end.addWidget(self.close_btn)
        v.addLayout(end)
        self.update_controls()
        self.readiness_timer = QTimer(self)
        self.readiness_timer.timeout.connect(self.update_controls)
        self.readiness_timer.start(500)

    def reset_result(self):
        self.epochs += 1
        self.stop_comparison()
        self.raw = self.clean = None
        self.waveform.set_audio(None)
        self.update_time()
        self.status.setText('준비')
        self.update_controls()

    def file_reference(self):
        key = self.ref_source.currentData()
        return self.window.reference_path(key) if key else self.ref_path

    def choose_ref(self):
        name, _ = QFileDialog.getOpenFileName(self, "레퍼런스 선택", filter=SOUND_FILES)
        if name:
            self.ref_path = Path(name)
            self.ref_display.setText(self.ref_path.name)
            self.reset_result()

    def choose_mix(self):
        name, _ = QFileDialog.getOpenFileName(self, "혼합 음성 선택", filter=SOUND_FILES)
        if name:
            self.mixture_path = Path(name)
            self.mix_display.setText(self.mixture_path.name)
            self.reset_result()

    def run_blocker(self):
        if self.live_mode:
            if self.window.engine.status().get("state") != "running":
                return "실시간 분리가 중지됐어요. 테스트를 닫고 다시 열어 주세요."
            return ""
        reason = self.window.inference_blocker()
        if reason:
            return reason
        if self.mode == "file":
            if self.ref_source.currentData() and not file_available(self.file_reference()):
                return "선택한 프로필의 음성이 없어요. 다른 프로필이나 단독 음성 파일을 선택하세요."
            missing = []
            if not file_available(self.mixture_path):
                missing.append("혼합 음성")
            if not file_available(self.file_reference()):
                missing.append("레퍼런스")
            if missing:
                return f"{'과 '.join(missing)} 파일을 선택해 주세요."
            return ""
        return self.window.input_blocker() or self.window.reference_blocker()

    def preview_device(self):
        return self.window.preview_device(self.out.currentData())

    def update_controls(self, *_):
        reason = "" if self.busy else self.run_blocker()
        self.go.setEnabled(not self.busy and not reason)
        show_hint(self.run_hint, reason)
        self.status.setVisible(not reason or self.status.text() != "준비")
        result_ready = self.raw is not None and self.clean is not None and not self.busy
        for w in (self.play_raw, self.play_clean, self.save):
            w.setEnabled(result_ready)
        device = self.preview_device()
        self.play_btn.setEnabled(result_ready and device is not None and not self.play_timer.isActive())
        show_hint(self.play_hint, "비교 음성을 들으려면 실제 헤드폰이나 스피커를 선택해 주세요."
                  if result_ready and device is None else "")
        self.stop_play.setEnabled(self.play_timer.isActive())
        if self.mode == "file":
            use_file = not self.ref_source.currentData()
            if self.ref_form.isRowVisible(self.ref_row) != use_file:
                self.ref_form.setRowVisible(self.ref_row, use_file)
            self.ref_source.setEnabled(not self.busy and self.ref_source.count() > 1)
            self.mix_choose.setEnabled(not self.busy)
            self.ref_choose.setEnabled(not self.busy and use_file)
        self.close_btn.setText("취소하고 닫기" if self.busy else "닫기")

    def start(self):
        if self.busy:
            return
        if self.run_blocker():
            self.update_controls()
            return
        try:
            if not self.live_mode:
                refs = [self.file_reference()] if self.mode == "file" else self.window.references()
                cfg = self.window.config()
            self.cancel = cancel_event = threading.Event()
            self.stop_comparison()
            self.busy = True
            self.raw = self.clean = None
            self.waveform.set_audio(None)
            self.update_time()
            self.epochs += 1
            epoch = self.epochs
            self.update_controls()
            if self.mode == "file":
                mixture = self.mixture_path
                self.status.setText("로컬에서 분리하는 중…")
                self.worker.run(("work", epoch),
                                lambda: (*api.file_separate(mixture, refs, self.window.model_dir, cfg,
                                                            cancel=cancel_event.is_set, output_rate=api.RATE), api.RATE))
            elif self.live_mode:
                self.test_id = self.window.engine.begin_test(seconds=10)
                self._live_test = True
                self.status.setText("실시간 녹음 중 (10초)…")
                self.capture_timer = QTimer(self)
                self.capture_timer.setSingleShot(True)
                self.capture_timer.timeout.connect(self.finish_live)
                self.capture_timer.start(10_100)
            else:
                dev = self.window.selected_input()
                if not dev:
                    raise ValueError("먼저 실제 마이크를 선택하세요.")
                import tempfile

                def mic_offline():
                    x = record_input(dev, 10, cancel_event, output_rate=api.RATE)
                    if cancel_event.is_set():
                        return None
                    with tempfile.TemporaryDirectory(prefix="voxdesk-mic-") as tmp:
                        target = Path(tmp) / "test-input.wav"
                        write_wav(target, x, api.RATE)
                        return (*api.file_separate(target, refs, self.window.model_dir, cfg,
                                                   cancel=cancel_event.is_set, output_rate=api.RATE), api.RATE)

                self.status.setText("로컬 녹음 (10초) 후 분리하는 중…")
                self.worker.run(("work", epoch), mic_offline)
        except Exception as exc:
            self.busy = False
            self.status.setText(str(exc))
            self.update_controls()

    def finish_live(self):
        if not self._live_test:
            return
        self._live_test = False
        engine = self.window.engine
        token = self.test_id
        self.worker.run(("work", self.epochs), lambda: (*engine.end_test(token), 48_000))

    def result(self, code, item, error):
        kind, epoch = code
        if kind == "play":
            if epoch == self.play_serial:
                self.finish_comparison(error)
            return
        if epoch != self.epochs:
            return
        self.test_id = None
        self.busy = False
        if error:
            self.status.setText(str(error))
        elif item is not None:
            a, b, sr = item
            if len(a) < sr or len(b) < sr:
                self.status.setText("녹음이 끊겼거나 결과가 너무 짧아요. 다시 시도해 주세요.")
            else:
                self.raw, self.clean, self.sr = a, b, sr
                self.wave_peak = float(max(np.max(np.abs(a)), np.max(np.abs(b)), .001))
                self.choose_take(self.source_group.checkedId())
                self.update_time()
                self.status.setText("비교할 준비가 됐어요. 재생하면서 A와 B를 바꿔 들어보세요.")
        self.update_controls()

    def choose_take(self, take):
        self.preview.choose(take)
        self.waveform.set_audio(self.raw if take == 0 else self.clean, self.wave_peak)

    def update_time(self):
        with self.preview.lock:
            fraction = self.preview.position
        duration = min(len(self.raw), len(self.clean)) / self.sr if self.raw is not None else 0
        def clock(t):
            minutes, seconds = divmod(int(t + .005), 60)
            return f"{minutes:02d}:{seconds:02d}"
        self.waveform.set_position(fraction if self.raw is not None else 0)
        self.play_time.setText(f"{clock(fraction * duration)} / {clock(duration)}")

    def stop_comparison(self):
        self.play_serial += 1
        self.preview.stop()
        self.play_timer.stop()
        self.stop_play.setEnabled(False)
        self.play_btn.setText("재생")
        self.play_btn.setEnabled(self.raw is not None and self.clean is not None
                                 and not self.busy and self.preview_device() is not None)

    def finish_comparison(self, error):
        self.stop_comparison()
        self.update_time()
        if error:
            self.status.setText(str(error))
        self.update_controls()

    def play(self):
        device = self.preview_device()
        if self.raw is None or self.clean is None or self.busy or device is None:
            self.update_controls()
            return
        try:
            if self.play_timer.isActive():
                return
            job = self.preview.prepare(self.raw, self.sr, device,
                                       self.window.output_index(), processed=self.clean)
            self.play_serial += 1
            self.play_timer.start()
            self.stop_play.setEnabled(True)
            self.play_btn.setText("재생 중")
            self.update_controls()
            self.worker.run(("play", self.play_serial), job)
        except Exception as exc:
            self.status.setText(str(exc))

    def save_clean(self):
        if self.clean is None:
            return
        f, _ = QFileDialog.getSaveFileName(self, "분리 결과 저장", "VoxDesk-분리.wav", "WAV (*.wav)")
        if f:
            try:
                p = Path(f)
                if p.suffix.lower() != ".wav":
                    p = p.with_suffix(".wav")
                write_wav(p, self.clean, self.sr)
                self.status.setText(f"저장 완료: {p.name}")
            except OSError as exc:
                self.status.setText(str(exc))

    def done(self, code):
        self.readiness_timer.stop()
        self.epochs += 1
        self.cancel.set()
        self.stop_comparison()
        if self.capture_timer:
            self.capture_timer.stop()
        self._live_test = False
        if self.test_id is not None:
            try:
                self.window.engine.cancel_test(self.test_id)
            except Exception:
                pass
            self.test_id = None
        super().done(code)


class NativeHooks(QAbstractNativeEventFilter):
    def __init__(self, window):
        super().__init__()
        self.window = window
        self.hwnd = int(window.winId())
        self.installed = False
        self.hotkey = False
        if sys.platform == "win32":
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.RegisterHotKey.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_uint)
            user32.RegisterHotKey.restype = ctypes.c_int
            user32.UnregisterHotKey.argtypes = (ctypes.c_void_p, ctypes.c_int)
            user32.UnregisterHotKey.restype = ctypes.c_int
            self._user32 = user32
            # MOD_ALT | MOD_CONTROL | MOD_NOREPEAT, VK_F9
            self.hotkey = bool(user32.RegisterHotKey(self.hwnd, HOTKEY_ID, 0x4003, 0x78))
            QApplication.instance().installNativeEventFilter(self)
            self.installed = True

    def unregister(self):
        if self.installed:
            QApplication.instance().removeNativeEventFilter(self)
            self.installed = False
        if self.hotkey:
            self._user32.UnregisterHotKey(self.hwnd, HOTKEY_ID)
            self.hotkey = False

    def nativeEventFilter(self, _kind, message):
        if sys.platform != "win32":
            return False, 0
        from ctypes import wintypes
        try:
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == 0x0312 and msg.wParam == HOTKEY_ID:
                QTimer.singleShot(0, self.window.toggle_run)
                return True, 0
            if msg.message == 0x0219 and msg.wParam in (0x0007, 0x8000, 0x8004):
                self.window.notify_change()
            if msg.message == 0x0218 and msg.wParam == 0x0004:
                QTimer.singleShot(0, self.window.suspended)
            if msg.message == 0x0218 and msg.wParam in (0x0007, 0x0012):
                QTimer.singleShot(0, self.window.resumed)
        except (ValueError, OSError, AttributeError, TypeError):
            pass
        return False, 0


class DeviceModelSections(QWidget):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(9)
        cable, cv = visual.card()
        self.device_card = cable
        layout.addWidget(cable)
        self.cable_summary, self.cable_more = self.section_header(cv, "가상 마이크", "가상 마이크")
        self.cable_details, dv = self.details(cv)
        self.cable_status = QLabel()
        self.cable_status.setTextFormat(Qt.TextFormat.PlainText)
        self.cable_status.setWordWrap(True)
        dv.addWidget(self.cable_status)
        self.cable_btn = QPushButton("VAC Lite 설치")
        self.cable_btn.clicked.connect(window.install_cable)
        self.rescan_btn = QPushButton("장치 다시 확인")
        self.rescan_btn.clicked.connect(window.refresh_devices)
        buttons = QHBoxLayout()
        buttons.addWidget(self.cable_btn)
        buttons.addWidget(self.rescan_btn)
        dv.addLayout(buttons)
        guide = visual.label("VoxDesk 출력: Line Out  ·  Discord/게임 입력: Line 1", "chip")
        guide.setWordWrap(True)
        guide.setToolTip(HELP)
        dv.addWidget(guide)
        self.cable_attribution = muted(
            f'VAC Lite는 수익 활동과 관계없는 가정용이에요. '
            f'<a href="{vac.LICENSING}">이용 조건</a> · '
            f'<a href="{vac.PRODUCT}">공식 사이트</a>')
        self.cable_attribution.setTextFormat(Qt.TextFormat.RichText)
        self.cable_attribution.setOpenExternalLinks(True)
        cv.addWidget(self.cable_attribution)
        self.cable_result = muted("")
        cv.addWidget(self.cable_result)

        model, mv = visual.card()
        self.model_card = model
        layout.addWidget(model)
        self.model_summary, self.model_more = self.section_header(mv, "음성 분리 모델", "분리 모델")
        self.voice_model = visual.Select()
        self.voice_model.setAccessibleName("분리 모델")
        add_combo(self.voice_model, [("VoxLock · 16 kHz", "voxlock16"),
                                     ("VoxDesk · 네이티브 48 kHz", "native48")], window.settings.voice_model)
        mv.addWidget(self.voice_model)
        self.model_details, md = self.details(mv)
        self.model_help = muted("")
        md.addWidget(self.model_help)
        self.precision = visual.Select()
        add_combo(self.precision, [
            ("INT8 · 기본 추천", "int8"), ("INT8-full", "int8-full"),
            ("FP16", "fp16"), ("FP32", "fp32"),
        ], window.config(window.settings.active_preset).precision)
        self.precision.currentIndexChanged.connect(self.precision_changed)
        self.model_status = QLabel()
        self.model_status.setTextFormat(Qt.TextFormat.PlainText)
        self.model_status.setWordWrap(True)
        self.progress = QProgressBar()
        self.model_btn = visual.role(QPushButton(), "primary")
        self.model_btn.clicked.connect(self.prepare_model)
        row = QHBoxLayout()
        row.addWidget(self.precision, 1)
        row.addWidget(self.model_btn)
        md.addLayout(row)
        md.addWidget(self.model_status)
        md.addWidget(self.progress)
        noise, nv = visual.card()
        layout.addWidget(noise)
        self.noise_card = noise
        nv.addWidget(visual.label("선택 설치 · DeepFilterNet3 소음 억제", "section"))
        self.noise_select = visual.Select()
        add_combo(self.noise_select, [("표준 · 8.0 MB", "standard"), ("저지연 · 36.4 MB", "low_latency")],
                  window.settings.active_noise)
        self.noise_btn = QPushButton()
        self.noise_btn.clicked.connect(lambda: window.install_noise(self.noise_select.currentData()))
        row = QHBoxLayout()
        row.addWidget(self.noise_select, 1)
        row.addWidget(self.noise_btn)
        nv.addLayout(row)
        self.noise_status = muted("")
        self.noise_status.setWordWrap(True)
        nv.addWidget(self.noise_status)
        self.noise_select.currentIndexChanged.connect(self.sync)
        self.cable_more.toggled.connect(self.sync)
        self.model_more.toggled.connect(self.sync)
        self.voice_model.currentIndexChanged.connect(self.select_family)
        self.sync()

    @staticmethod
    def section_header(layout, title_text, short_name):
        row = QHBoxLayout()
        row.addWidget(visual.label(title_text, "section"))
        row.addStretch()
        status = visual.label("", "badge")
        row.addWidget(status)
        more = QPushButton("자세히")
        more.setCheckable(True)
        more.setAutoDefault(False)
        more.setAccessibleName(f"{short_name} 자세히")
        row.addWidget(more)
        layout.addLayout(row)
        return status, more

    @staticmethod
    def details(layout):
        panel = QWidget()
        body = QVBoxLayout(panel)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(8)
        layout.addWidget(panel)
        return panel, body

    @staticmethod
    def detail_state(more, panel, ready, short_name):
        if not ready:
            # Missing, checking, failed or downloading: don't hide the action/status.
            with QSignalBlocker(more):
                more.setChecked(False)
        opened = more.isChecked()
        more.setText("접기" if opened else "자세히")
        more.setAccessibleName(f"{short_name} {'접기' if opened else '자세히'}")
        more.setVisible(ready)
        panel.setVisible(not ready or opened)

    def select_effective(self):
        cfg = self.window.config(native=self.voice_model.currentData() == "native48")
        with QSignalBlocker(self.precision):
            self.precision.setCurrentIndex(self.precision.findData(cfg.precision))
        self.sync()

    def select_family(self):
        self.select_effective()
        selected = self.selected_model()
        self.sync()
        if self.window.model_event is None and selected != self.window.active_model():
            self.window.check_models(precision=selected)

    def precision_changed(self):
        selected = self.selected_model()
        if native48.is_key(selected) and self.window.model_event is None and selected != self.window.active_model():
            self.window.check_models(precision=selected)
        self.sync()

    def selected_model(self):
        precision = self.precision.currentData()
        return native48.key(precision) if self.voice_model.currentData() == "native48" else precision

    def sync(self, *_):
        w = self.window
        busy = w.cable_event is not None
        variant = self.noise_select.currentData()
        downloading = w.noise_event is not None
        installed = w.noise_store.installed(variant)
        selected = variant == w.settings.active_noise
        self.noise_select.setEnabled(not downloading and not w.model_online and not w.requested and not w.busy_mode)
        self.noise_btn.setText("다운로드 취소" if downloading else "선택됨" if installed and selected
                               else "모델 선택" if installed else "모델 설치 및 선택")
        self.noise_btn.setEnabled(not w.model_online and not w.requested and not w.busy_mode and
                                  (not w.noise_event.is_set() if downloading else not (installed and selected)))
        self.noise_status.setText(w.noise_note or (
            "저지연 모델은 동시 발화와 박수 억제 결과가 표준과 다를 수 있어요." if variant == "low_latency" else
            "설치됨 · 오프라인 사용 가능" if installed else
            "필요한 모델만 GitHub에서 받습니다. VoxLock만 쓰려면 사용자 설정에서 마이크 소음 억제를 끄세요."))
        cable = w.cable_state
        labels = {
            "checking": "Windows에서 장치를 확인하는 중…",
            "missing": "VAC Lite가 없어요. 설치하면 PC 재부팅이 필요할 수 있어요.",
            "registered": "가상 장치 일부만 보이거나 이름이 달라요. 재설치하지 않고, Windows 소리 설정이나 재부팅 후 다시 확인해 주세요.",
            "ready": "VAC Line 1을 찾았어요. 게임의 마이크로 Line 1을 선택하세요.",
            "error": "Windows에서 설치 여부를 확인하지 못했어요. 장치를 다시 확인해 주세요.",
        }
        cable_ready = cable == "ready" and not busy
        self.cable_summary.setText("VAC 연결됨" if cable_ready else "")
        self.cable_summary.setVisible(cable_ready)
        self.detail_state(self.cable_more, self.cable_details, cable_ready, "가상 마이크")
        self.cable_status.setText(w.cable_note or labels[cable])
        self.cable_result.setText(w.cable_settings_note)
        self.cable_result.setVisible(bool(w.cable_settings_note))
        self.cable_btn.setEnabled(w.cable_available and cable == "missing" and not busy
                                  and not w.requested and not w.busy_mode)
        self.rescan_btn.setEnabled(not (busy or w.requested or w.busy_mode))
        self.voice_model.setEnabled(w.model_event is None and not downloading and not w.requested and not w.busy_mode)
        self.precision.setEnabled(w.model_event is None and not downloading)
        selected, effective = self.selected_model(), w.active_model()
        native = native48.is_key(selected)
        self.model_help.setText("등록과 분리 모두 48 kHz · FP16은 혼합 정밀도입니다." if native else
                                "16 kHz 프로필을 사용합니다. 현재 프리셋의 모델 정밀도를 선택하세요.")
        store = w.store_for(selected)
        ready = store.ready(selected)
        model_ready = (w.model_event is None and not w.model_error and
                       self.voice_model.currentData() == w.settings.voice_model and
                       selected == effective and ready)
        active = f"48 kHz · {w.config().precision.upper()} 사용 중" if w.is_native48 else f"{effective.upper()} 사용 중"
        if not w.is_native48 and native:
            active = f"16 kHz · {effective.upper()} 사용 중"
        self.model_summary.setText(active if w.model_ready() else "")
        self.model_summary.setVisible(w.model_ready())
        self.detail_state(self.model_more, self.model_details, model_ready, "분리 모델")
        self.progress.setVisible(w.model_online)
        self.progress.setRange(w.model_bar.minimum(), w.model_bar.maximum())
        self.progress.setValue(w.model_bar.value())
        if w.model_online:
            self.model_status.setText(w.model_hint.text())
            self.model_btn.setText("다운로드 취소")
            self.model_btn.setEnabled(w.model_button.isEnabled())
        elif w.model_event is not None:
            self.model_status.setText("이 PC에 있는 모델을 확인하는 중…")
            self.model_btn.setText("확인 중")
            self.model_btn.setEnabled(False)
        else:
            if ready:
                note = "이 모델을 오프라인으로 쓸 수 있어요."
            else:
                amount = store.bytes_needed(selected) / 1e6
                note = f"최대 {amount:.1f} MB · Hugging Face에서 모델만 받아요."
                if native:
                    note += " 비공개 저장소는 읽기 권한이 필요해요."
            if w.model_error and w.model_precision in (selected, None):
                note = f"{w.model_error}\n{note}"
            self.model_status.setText(note)
            self.model_btn.setText("사용 중" if ready and selected == effective
                                   else "모델 사용" if ready else "다운로드 후 사용" if native else "모델 설치")
            self.model_btn.setEnabled(not downloading and not w.requested and not w.busy_mode and
                                      not (ready and selected == effective))

    def prepare_model(self):
        w = self.window
        if w.model_online:
            w.click_model()
            self.sync()
            return
        if w.model_event is not None or w.requested or w.busy_mode:
            return
        if w.settings_dialog.preferences.draft_preset != w.settings.active_preset:
            QMessageBox.information(self, "저장하지 않은 프리셋",
                                    "모델을 바꾸기 전에 프리셋을 저장하거나 변경 취소를 눌러 주세요.")
            return
        precision = self.selected_model()
        family = self.voice_model.currentData()
        if family != w.settings.voice_model or native48.is_key(precision):
            hub = w.settings_dialog
            if hub.preferences.dirty() or hub.profiles.pending_voice is not None or hub.profiles.recording:
                QMessageBox.information(self, "저장하지 않은 변경", "모델을 바꾸기 전에 설정이나 음성 교체를 완료해 주세요.")
                return
            if w.store_for(precision).ready(precision):
                w.apply_model(precision)
                return
            token = None
            if native48.is_key(precision):
                token, ok = QInputDialog.getText(self, "Hugging Face 모델 다운로드",
                    f"{native48.REPO}\n비공개 모델은 읽기 토큰을 입력하세요. 토큰은 저장하지 않습니다.\n공개 모델은 빈칸으로 진행할 수 있어요.",
                    QLineEdit.EchoMode.Password)
                if not ok:
                    return
                token = token.strip()
            w.check_models(online=True, precision=precision, token=token, activate=True)
            return
        if precision != w.config().precision:
            if w.settings_dialog.preferences.dirty():
                QMessageBox.information(self, "저장하지 않은 설정",
                                        "모델을 바꾸기 전에 설정을 저장하거나 변경 취소를 눌러 주세요.")
                return
            overrides = dict(w.settings.active_options)
            preset = w.settings.active_preset
            old = overrides.get(preset)
            overrides[preset] = {**(old if isinstance(old, dict) else {}), "precision": precision}
            updated = w.settings.processing(advanced=overrides)
            try:
                updated.save(w.settings_path)
            except (OSError, ValueError) as exc:
                say_error(self, exc)
                return
            w.settings = updated
            w.refresh_preset_hint()
            w.settings_dialog.preferences.reload()
        w.check_models(online=True)
        self.sync()


class SettingsHub(QDialog):
    PAGES = {
        "general": ("일반", "화면 테마와 Windows 시작 동작을 설정해요."),
        "profiles": ("음성 프로필", "등록 화자와 음성 샘플을 관리해요."),
        "processing": ("음성 처리", "가상 마이크를 연결하고 모델, 추론 속도와 음질을 설정해요."),
    }

    def __init__(self, window, page, *, first=False):
        super().__init__(window)
        self.window = window
        self.first = first
        self.visited_processing = False
        self.setWindowTitle("VoxDesk 설정")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(720, 595)
        self.setMinimumSize(630, 390)
        screen = self.screen()
        if screen:
            area = screen.availableGeometry()
            self.resize(min(self.width(), area.width()-30), min(self.height(), area.height()-55))
        self.preferences = Preferences(window, self)
        self.setup = DeviceModelSections(window)
        self.preferences.processing.layout().insertWidget(0, self.setup)
        self.profiles = ProfilesPage(window)
        self.stack = QStackedWidget()
        self.nav = {}
        self.pages = {}
        self.group = QButtonGroup(self)
        sidebar = visual.role(QWidget(), "settingsRail")
        sidebar.setFixedWidth(140)
        rail = QVBoxLayout(sidebar)
        rail.setContentsMargins(9, 14, 9, 10)
        rail.addWidget(visual.label("V O X D E S K", "eyebrow"))
        rail.addSpacing(10)
        for key, widget in (("general", self.preferences.general),
                            ("profiles", self.profiles), ("processing", self.preferences.processing)):
            btn = visual.role(QPushButton(self.PAGES[key][0]), "settingsNav")
            btn.setCheckable(True)
            btn.setAutoDefault(False)
            self.group.addButton(btn)
            btn.clicked.connect(lambda checked=False, key=key: self.navigate(key))
            rail.addWidget(btn)
            self.nav[key] = btn
            scroll = QScrollArea()
            scroll.setFrameShape(QScrollArea.Shape.NoFrame)
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setWidget(widget)
            self.stack.addWidget(scroll)
            self.pages[key] = scroll
        rail.addStretch()
        self.heading = title("")
        self.description = muted("")
        self.note = visual.label("", "caption")
        self.note.setWordWrap(True)
        self.save_btn = visual.role(QPushButton("저장"), "primary")
        self.save_btn.clicked.connect(self.preferences.apply)
        self.discard_btn = QPushButton("변경 취소")
        self.discard_btn.clicked.connect(self.discard)
        self.done_btn = QPushButton()
        self.done_btn.clicked.connect(self.accept)
        bar = QHBoxLayout()
        bar.addWidget(self.note, 1)
        for btn in (self.discard_btn, self.save_btn, self.done_btn):
            btn.setAutoDefault(False)
            bar.addWidget(btn)
        content = QVBoxLayout()
        content.setSpacing(9)
        content.addWidget(self.heading)
        content.addWidget(self.description)
        content.addWidget(self.stack, 1)
        content.addWidget(visual.rule())
        content.addLayout(bar)
        root = QHBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 13)
        root.setSpacing(17)
        root.addWidget(sidebar)
        root.addLayout(content, 1)
        self.current_page = ""
        self.navigate(page)

    def navigate(self, page):
        if (self.profiles.recording or self.window.cable_event is not None) and page != self.current_page:
            return
        if self.current_page == "profiles" and page != "profiles":
            self.profiles.preview.stop()
        self.current_page = page
        self.visited_processing |= page == "processing"
        self.heading.setText(self.PAGES[page][0])
        self.description.setText("먼저 가상 마이크와 모델을 준비하세요. 설치는 건너뛰어도 돼요."
                                 if self.first and page == "processing" else self.PAGES[page][1])
        self.nav[page].setChecked(True)
        self.nav[page].setFocus(Qt.FocusReason.OtherFocusReason)
        self.stack.setCurrentWidget(self.pages[page])
        if page == "profiles":
            previous = self.profiles.preview_out.currentData()
            add_combo(self.profiles.preview_out, self.window.preview_options(), previous)
            self.profiles.update_info()
        self.sync()

    def scroll_to_model(self):
        if self.current_page != "processing":
            return
        scroll = self.pages["processing"]
        scroll.widget().layout().activate()
        anchor = self.setup.model_card
        y = anchor.mapTo(scroll.widget(), anchor.rect().topLeft()).y()
        scroll.verticalScrollBar().setValue(y)

    def discard(self):
        self.preferences.reload()
        self.sync()

    def sync(self, *_):
        if not hasattr(self, "done_btn"):
            return
        self.setup.sync()
        busy = self.profiles.recording or self.window.cable_event is not None
        for key, button in self.nav.items():
            button.setEnabled(not busy or key == self.current_page)
        dirty = self.preferences.dirty()
        self.save_btn.setEnabled(dirty and not (busy or self.window.model_online))
        self.discard_btn.setVisible(dirty)
        self.discard_btn.setEnabled(not busy)
        self.save_btn.setVisible(dirty)
        self.done_btn.setEnabled(not busy)
        self.note.setText("다운로드가 끝난 뒤 저장할 수 있어요." if dirty and self.window.model_online else
                          "저장하지 않은 변경이 있어요." if dirty else
                          "이 PC에만 저장" if self.current_page == "profiles" else "")
        deferred = self.first and self.current_page == "processing" and (
            not self.window.model_ready() or self.window.cable_state != "ready" or
            (self.window.config().denoise and not self.window.noise_store.installed(self.window.settings.active_noise)))
        self.done_btn.setText("나중에 / 메인으로" if deferred else "닫기")

    def done(self, code):
        if self.window.cable_event is not None:
            return
        if self.profiles.recording:
            self.profiles.status.setText("녹음 또는 가져오기가 끝나면 닫을 수 있어요.")
            return
        if self.preferences.dirty() and QMessageBox.question(
                self, "저장하지 않은 설정", "저장하지 않은 설정 변경을 버릴까요?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        self.profiles.stop_preview()
        super().done(code)


class MainWindow(QMainWindow):
    noise_progress = Signal(object, int, int)
    model_progress = Signal(object, int, int)
    cable_progress = Signal(object, str)

    def __init__(self, model_dir: Path, *, settings_dir: Path | None = None, engine=None,
                 model_store=None):
        super().__init__()
        self.root = settings_dir or data_dir()
        self.native_models = native48.Native48Store(self.root)
        self.pending_model_dialog = None
        self.models = model_store if model_store is not None else ModelStore(self.root, model_dir)
        self.model_dir = self.models.root
        self.noise_store = DeepFilterStore(self.root)
        self.noise_event = None
        self.noise_note = ""
        self.noise_progress.connect(self.on_noise_progress, Qt.ConnectionType.QueuedConnection)
        self.model_event = None
        self.model_precision = None
        self.model_checked = None
        self.model_online = False
        self.model_error = ""
        self.settings_dialog = None
        self.modal_active = False
        self.cable_available = vac.supported()
        self.cable_event = None
        self.cable_state = "checking"
        self.cable_restart_required = False
        self.cable_note = ""
        self.cable_settings_note = ""
        self.cable_progress.connect(self.on_cable_progress, Qt.ConnectionType.QueuedConnection)
        self.model_progress.connect(self.on_model_progress, Qt.ConnectionType.QueuedConnection)
        self.settings_path = self.root / "settings.json"
        self.settings = Settings.load(self.settings_path)
        if not self.is_native48 and self.settings.active_preset != "custom" and "custom" not in self.settings.active_options:
            legacy = self.config(include_legacy=True)
            if legacy != self.config():
                self.settings.active_options["custom"] = asdict(legacy)
                self.settings = self.settings.processing(preset="custom")
        self.profiles = self.profile_store()
        self.engine = engine if engine is not None else api.LiveEngine(self.model_dir, session_root=self.root / "live-sessions")
        self.gpu = False
        self.gpu_checked = False
        self.devices_checking = True
        self.devices_failed = False
        self.last_live_state = None
        self.device_map = {}
        self.worker = Worker(self.on_job, self)
        self.requested = False
        self.busy_mode = ""
        self.last_ui_error = ""
        self.start_worker = None
        self.generation = 0
        self.device_generation = 0
        self.suspend_active = False
        self.resume_requested = False
        self.exiting = False
        self.pending_refresh = False
        self.main_delay = None
        self.setWindowTitle("VoxDesk 1.3.0 · 미리보기" if os.getenv("VOXDESK_LOCAL_PREVIEW") else "VoxDesk")
        self.setWindowIcon(app_icon())
        self.setMinimumSize(340, 260)
        self.resize(520, 620)
        self._auto_height = self.height()
        self.title_label = title("VoxDesk")
        self.state = visual.label("● 준비", "state")
        brand = QVBoxLayout()
        brand.setSpacing(1)
        brand.addWidget(self.title_label)
        brand.addWidget(visual.label("LIVE AUDIO  /  실시간 음성 분리", "eyebrow"))
        header = QHBoxLayout()
        header.addWidget(visual.SignalMark(), 0, Qt.AlignmentFlag.AlignVCenter)
        header.addSpacing(5)
        header.addLayout(brand)
        header.addStretch()
        header.addWidget(self.state, 0, Qt.AlignmentFlag.AlignVCenter)
        self.statusline = QLabel("분리를 켜기 전에 마이크, CABLE, 음성 프로필을 선택하세요.")
        self.statusline.setWordWrap(True)
        self.statusline.setMinimumHeight(22)
        self.route_hint = visual.label("내 마이크  →  음성 분리  →  가상 마이크", "chip")
        self.route_hint.setWordWrap(True)
        self.route_detail = visual.label("게임 입력에서 Line 1 (Virtual Audio Cable)을 선택하세요.", "caption")
        self.route_detail.setWordWrap(True)
        self.input = visual.Select()
        self.output = visual.Select()
        self.profile = visual.Select()
        self.preset = visual.Select()
        for cb in (self.input, self.output, self.profile):
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(21)
        add_combo(self.preset, [(name, key) for key, name in PRESET_NAMES.items()], self.settings.active_preset)
        self.refresh_btn = QPushButton("새로고침")
        self.settings_btn = QPushButton("설정")
        self.profile_btn = QPushButton("관리")
        self.refresh_btn.clicked.connect(self.refresh_devices)
        self.settings_btn.clicked.connect(lambda: self.open_settings())
        header.addWidget(self.settings_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        self.profile_btn.clicked.connect(self.edit_profiles)
        self.input.currentIndexChanged.connect(self.selection_changed)
        self.output.currentIndexChanged.connect(self.selection_changed)
        self.profile.currentIndexChanged.connect(self.selection_changed)
        self.preset.currentIndexChanged.connect(self.selection_changed)
        self.form = QFormLayout()
        self.form.setVerticalSpacing(7)
        self.form.setLabelAlignment(Qt.AlignmentFlag.AlignVCenter)
        for label, combo, button in (("입력 마이크", self.input, self.refresh_btn),
                                     ("가상 출력", self.output, None),
                                     ("음성 프로필", self.profile, self.profile_btn),
                                     ("프리셋", self.preset, None)):
            host = QWidget()
            host.setMinimumHeight(32)
            row = QHBoxLayout(host)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(7)
            row.addWidget(combo, 1)
            if button:
                row.addWidget(button)
            self.form.addRow(label, host)
            if combo is self.preset:
                self.preset_row = host
        self.profile_hint = muted("")
        self.preset_hint = muted("")
        self.in_meter, self.out_meter = visual.SignalMeter(), visual.SignalMeter(processed=True)
        for meter in (self.in_meter, self.out_meter):
            meter.setRange(0, 100)
            meter.setValue(0)
            meter.setTextVisible(False)
            meter.setFixedHeight(10)
        meters = QFormLayout()
        visual.role(self.out_meter, "processed")
        self.in_meter.setAccessibleName("원본 음성 레벨")
        self.out_meter.setAccessibleName("분리 음성 레벨")
        meters.addRow("원본 레벨", self.in_meter)
        meters.addRow("분리 레벨", self.out_meter)
        self.timing = muted("지연 — · 처리 엔진 —")
        self.model_panel = QWidget()
        model_layout = QVBoxLayout(self.model_panel)
        model_layout.setContentsMargins(0, 0, 0, 0)
        self.model_hint = QLabel()
        self.model_hint.setWordWrap(True)
        self.model_hint.setTextFormat(Qt.TextFormat.PlainText)
        self.model_bar = QProgressBar()
        self.model_bar.setAccessibleName("모델 다운로드 진행률")
        self.model_button = QPushButton("모델 다운로드")
        self.model_button.clicked.connect(self.open_model_settings)
        for widget in (self.model_hint, self.model_bar, self.model_button):
            model_layout.addWidget(widget)
        self.toggle = visual.role(QPushButton("음성 분리 켜기"), "primary")
        self.toggle.setMinimumHeight(32)
        self.toggle.clicked.connect(self.toggle_run)
        self.live_hint = muted("")
        self.tests_hint = muted("")
        self.mic_test = QPushButton("마이크 테스트")
        self.mic_test.clicked.connect(self.test_mic)
        self.file_test = QPushButton("파일 테스트")
        self.file_test.clicked.connect(self.test_file)
        actions = QHBoxLayout()
        actions.addWidget(self.mic_test)
        actions.addWidget(self.file_test)
        actions.addStretch()
        self.hotkey_label = muted("Ctrl+Alt+F9 · 켜기/끄기")
        actions.addWidget(self.hotkey_label)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)
        layout.addLayout(header)
        monitor, mon = visual.card()
        self.monitor_card = visual.role(monitor, "monitor")
        monitor_header = QHBoxLayout()
        monitor_header.addWidget(visual.label("실시간 모니터", "section"))
        monitor_header.addStretch()
        monitor_header.addWidget(visual.label("SIGNAL LEVEL", "caption"))
        mon.addLayout(monitor_header)
        mon.addLayout(meters)
        marks = QHBoxLayout()
        marks.addSpacing(60)
        for i, label in enumerate(("-60 dB", "-40", "-20", "0")):
            if i:
                marks.addStretch()
            marks.addWidget(visual.label(label, "meterMark"))
        mon.addLayout(marks)
        mon.addWidget(visual.rule())
        visual.role(self.timing, "caption")
        live_row = QHBoxLayout()
        live_row.addWidget(self.timing, 1)
        live_row.addWidget(self.toggle)
        mon.addLayout(live_row)
        mon.addWidget(self.live_hint)
        layout.addWidget(monitor)
        route, route_v = visual.card()
        device_header = QHBoxLayout()
        device_header.addWidget(visual.label("오디오 연결", "section"))
        device_header.addStretch()
        device_header.addWidget(visual.label("DEVICES", "caption"))
        route_v.addLayout(device_header)
        route_v.addLayout(self.form)
        route_v.addWidget(visual.rule())
        route_v.addWidget(self.route_hint)
        route_v.addWidget(self.route_detail)
        # Profile sample count stays visible as a tooltip; technical tuning is in Settings.
        self.profile_hint.hide()
        self.preset_hint.hide()
        layout.addWidget(route)
        layout.addWidget(self.model_panel)
        visual.role(self.statusline, "secondary")
        layout.addWidget(self.statusline)
        layout.addLayout(actions)
        layout.addWidget(self.tests_hint)
        layout.addStretch(1)
        self.main_scroll = QScrollArea()
        self.main_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.main_scroll.setWidgetResizable(True)
        self.main_scroll.setWidget(panel)
        self.setCentralWidget(self.main_scroll)
        self.guard_controls()
        self.setup_tray()
        self.hooks = NativeHooks(self)
        self.shortcut = QShortcut(QKeySequence("Ctrl+Alt+F9"), self)
        self.shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self.shortcut.activated.connect(self.toggle_run)
        self.refresh_action_readiness()
        if sys.platform == "win32" and not self.hooks.hotkey:
            self.hotkey_label.setText("Ctrl+Alt+F9 · 창 전용")
        self.poll = QTimer(self)
        self.poll.timeout.connect(self.status_update)
        self.poll.start(100)
        # Files can also disappear outside VoxDesk; keep the buttons honest without
        # querying file metadata at the meter's 10 Hz refresh rate.
        self.readiness_timer = QTimer(self)
        self.readiness_timer.timeout.connect(self.refresh_action_readiness)
        self.readiness_timer.start(1000)
        self.refresh_timer = QTimer(self)
        self.refresh_timer.setSingleShot(True)
        self.refresh_timer.timeout.connect(self.refresh_devices)
        self.refresh_profiles()
        self.refresh_preset_hint()
        self.refresh_devices()
        self.worker.run(("gpu", 0), api.gpu_available)
        self.check_models()

    @property
    def is_native48(self):
        return self.settings.voice_model == "native48"

    @property
    def active_profile(self):
        return self.settings.profile48 if self.is_native48 else self.settings.profile

    def profile_store(self):
        if self.is_native48:
            return ProfileStore(self.root / "profiles48", rate=api.RATE)
        return ProfileStore(self.root / "profiles")

    def active_model(self):
        return native48.key(self.config().precision) if self.is_native48 else self.config().precision

    def store_for(self, precision):
        return self.native_models if native48.is_key(precision) else self.models

    def apply_model(self, precision):
        hub = self.settings_dialog
        if (not hub or self.requested or self.busy_mode or self.model_event is not None
                or hub.profiles.recording or hub.profiles.pending_voice is not None
                or hub.preferences.dirty() or not self.store_for(precision).ready(precision)):
            return
        family = "native48" if native48.is_key(precision) else "voxlock16"
        updated = replace(self.settings, voice_model=family)
        old = updated.active_options.get(updated.active_preset)
        value = native48.precision(precision) if family == "native48" else precision
        opts = {**(old if isinstance(old, dict) else {}), "precision": value}
        updated = updated.processing(advanced={**updated.active_options, updated.active_preset: opts})
        try:
            updated.save(self.settings_path)
        except (ValueError, OSError) as exc:
            say_error(hub, exc)
            return
        self.settings = updated
        self.profiles = self.profile_store()
        with QSignalBlocker(self.preset):
            self.preset.setCurrentIndex(self.preset.findData(updated.active_preset))
        with QSignalBlocker(hub.setup.noise_select):
            hub.setup.noise_select.setCurrentIndex(hub.setup.noise_select.findData(updated.active_noise))
        self.noise_note = ""
        self.model_checked = precision
        self.model_error = self.last_ui_error = ""
        self.refresh_profiles()
        hub.profiles.switch_store()
        hub.preferences.reload()
        hub.setup.select_effective()
        hub.sync()
        self.fit_main_layout()

    def model_ready(self):
        key = self.active_model()
        return self.store_for(key).ready(key)

    def refresh_model_panel(self):
        precision = self.active_model()
        checking = self.model_event is not None
        online = checking and self.model_online
        self.model_panel.setVisible(checking or not self.model_ready())
        self.model_bar.setVisible(online)
        self.model_button.setVisible(not checking or online)
        self.model_button.setEnabled(not self.requested and not self.busy_mode and
                                     not (checking and self.model_event.is_set()))
        self.model_button.setText("다운로드 보기" if online else "모델 설정 열기")
        if online:
            self.model_hint.setText(f"{'48 kHz' if native48.is_key(self.model_precision) else self.model_precision.upper()} 모델을 내려받는 중…")
        elif checking:
            self.model_hint.setText("이 PC에 있는 모델을 확인하는 중…")
        elif not self.model_ready():
            need = self.store_for(precision).bytes_needed(precision) / 1_000_000
            hint = (f"{'48 kHz' if self.is_native48 else precision.upper()} 모델 필요 · 약 {need:.1f} MB\n"
                    "Hugging Face에서 모델만 받아요. 음성이나 프로필은 보내지 않아요.")
            self.model_hint.setText(f"{self.model_error}\n{hint}" if self.model_error else hint)
        self.fit_main_layout()
        self.sync_settings()

    def check_models(self, *, online=False, precision=None, token=None, activate=False):
        if self.model_event is not None or self.exiting:
            return
        explicit = precision is not None
        precision = precision or self.active_model()
        if not online and not explicit and self.model_checked == precision:
            return
        event = threading.Event()
        self.model_event = event
        self.model_precision = precision
        self.pending_model_dialog = self.settings_dialog if activate else None
        self.model_online = online
        self.model_error = ""
        self.model_bar.setRange(0, 0)
        self.refresh_model_panel()
        self.guard_controls()
        store = self.store_for(precision)
        def prepare():
            progress = lambda done, total: self.model_progress.emit(event, done, total)
            if token and native48.is_key(precision):
                # Do not retain a token in a widget, cached store or saved configuration.
                native48.Native48Store(self.root, token=token).prepare(
                    precision, online=True, cancel=event.is_set, progress=progress)
                return store.prepare(precision, cancel=event.is_set)
            return store.prepare(precision, online=online, cancel=event.is_set, progress=progress)
        self.worker.run(("models", event), prepare)

    def click_model(self):
        if self.model_event is not None:
            if self.model_online:
                self.model_event.set()
                self.model_button.setEnabled(False)
                self.model_hint.setText("다운로드를 취소하는 중…")
                self.sync_settings()
            return
        if not self.requested and not self.busy_mode and not self.model_ready():
            self.check_models(online=True)

    def install_noise(self, variant):
        if self.noise_event is not None:
            self.noise_event.set()
            self.noise_note = "다운로드를 취소하는 중…"
            self.sync_settings()
            return
        if self.exiting or self.requested or self.busy_mode:
            return
        event = threading.Event()
        self.noise_event = event
        self.noise_note = "DeepFilterNet3 모델을 확인하는 중…"
        self.sync_settings()
        self.guard_controls()
        self.worker.run(("noise", (event, variant)), lambda: self.noise_store.prepare(
            variant, online=True, cancel=event.is_set,
            progress=lambda done, total: self.noise_progress.emit(event, done, total)))

    def on_noise_progress(self, event, done, total):
        if not self.exiting and event is self.noise_event and not event.is_set():
            self.noise_note = f"DeepFilterNet3 다운로드 · {done / 1e6:.1f} / {total / 1e6:.1f} MB"
            self.sync_settings()

    def on_model_progress(self, event, done, total):
        if self.exiting or event is not self.model_event or event.is_set():
            return
        self.model_bar.setRange(0, 100)
        self.model_bar.setValue(done * 100 // total)
        self.model_hint.setText(f"{'48 kHz' if native48.is_key(self.model_precision) else self.model_precision.upper()} 모델 · {done/1e6:.1f} / {total/1e6:.1f} MB")
        self.sync_settings()

    def setup_tray(self):
        self.tray = QSystemTrayIcon(self.windowIcon(), self)
        self.tray.setToolTip("VoxDesk · 중지")
        self.tray_menu = QMenu(self)
        self.audio_debug = AudioDebugLog(self.root)
        self.debug_action = QAction("오디오 디버그 로그 기록", self)
        self.debug_action.setCheckable(True)
        self.debug_action.setChecked(self.audio_debug.enabled)
        self.debug_action.toggled.connect(self.toggle_audio_debug)
        if hasattr(self.engine, "set_debug"):
            self.engine.set_debug(self.audio_debug.enabled)
        open_ = QAction("VoxDesk 열기", self)
        open_.triggered.connect(self.show_window)
        self.tray_toggle = QAction("음성 분리 켜기", self)
        self.tray_toggle.triggered.connect(self.toggle_run)
        quit_ = QAction("종료", self)
        quit_.triggered.connect(self.request_shutdown)
        for action in (open_, self.tray_toggle, self.debug_action, quit_):
            self.tray_menu.addAction(action)
        self.tray.setContextMenu(self.tray_menu)
        self.tray.activated.connect(
            lambda reason: self.show_window()
            if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick) else None)
        self.tray_usable = bool(QSystemTrayIcon.isSystemTrayAvailable())
        if self.tray_usable:
            self.tray.show()

    def show_window(self):
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def sync_settings(self):
        if self.settings_dialog is not None:
            self.settings_dialog.sync()

    def open_model_settings(self):
        self.open_settings("processing")
        dialog = self.settings_dialog
        if dialog is not None:
            # Scroll after the page has been laid out, including when first opened.
            QTimer.singleShot(0, dialog, dialog.scroll_to_model)

    def open_settings(self, page="general", *, first=False):
        if self.exiting or self.requested or self.busy_mode or self.modal_active:
            return
        if self.settings_dialog is not None:
            self.settings_dialog.navigate(page)
            self.settings_dialog.raise_()
            self.settings_dialog.activateWindow()
            return
        dialog = self.settings_dialog = SettingsHub(self, page, first=first)
        dialog.finished.connect(self.settings_closed)
        dialog.open()
        self.guard_controls()

    def settings_closed(self, _result):
        dialog, self.settings_dialog = self.settings_dialog, None
        if dialog.visited_processing:
            self.settings.setup_seen = True
        if dialog.profiles.changed:
            self.refresh_profiles()
        else:
            self.save()
        self.guard_controls()
        if self.pending_refresh or self.resume_requested:
            self.notify_change()

    def first_setup(self):
        if not self.settings.setup_seen and self.isVisible():
            self.open_settings("processing", first=True)

    def install_cable(self):
        if (not self.cable_available or self.cable_state != "missing" or self.cable_event
                or self.requested or self.busy_mode or self.exiting):
            return
        parent = self.settings_dialog or self
        reply = QMessageBox.question(
            parent, "VAC Lite 설치",
            "공식 서버에서 VAC Lite 4.71을 내려받습니다.<br><br>"
            f'<a href="{vac.LICENSING}">VAC Lite 이용 조건</a>에 동의하고 드라이버를 추가할까요?<br>'
            "수익 활동과 관계없는 가정용입니다. Windows 관리자 승인이 필요해요.<br>"
            "기존 기본 스피커·마이크와 통신 장치를 유지합니다.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if reply != QMessageBox.StandardButton.Yes:
            return
        event = self.cable_event = threading.Event()
        hwnd = int(self.winId())
        self.cable_note = "VAC Lite 설치를 준비하는 중…"
        self.cable_settings_note = ""
        self.guard_controls()
        self.sync_settings()
        self.worker.run(("cable", event), lambda: vac.install(
            hwnd, cancel=event.is_set,
            status=lambda message: self.cable_progress.emit(event, message),
            endpoint_ready=self.cable_endpoints_ready, rescan=self.rescan_installed_cable))

    def enable_installed_output_period(self):
        advanced = {**self.settings.active_options, "cable_short_period_default": True}
        custom = advanced.get("custom")
        if isinstance(custom, dict) and custom:
            advanced["custom"] = {**custom, "short_output_period": True}
        updated = self.settings.processing(advanced=advanced)
        updated.save(self.settings_path)
        self.settings = updated
        if self.settings_dialog is not None:
            self.settings_dialog.preferences.cable_default_changed()

    def rescan_installed_cable(self):
        # WDM-KS discovery is fixed at Pa_Initialize. This runs only while
        # setup owns the idle audio UI, after pending preview streams close.
        with Playback.stream_lock:
            rows = api.devices(reopen=True)
        render, capture = vac.endpoints(endpoint_keys(rows))
        return bool(render and capture and any(vac.is_ks_render(dev) for dev in rows))

    def cable_endpoints_ready(self):
        try:
            render, capture = vac.endpoints(endpoint_keys(api.devices(refresh=True)))
        except (RuntimeError, OSError):
            return False
        return vac.endpoint_state(render, capture) == "ready"

    def on_cable_progress(self, event, message):
        if event is self.cable_event and not self.exiting:
            self.cable_note = message
            self.sync_settings()

    def probe_devices(self):
        rows = api.devices(refresh=True)
        render, capture = vac.endpoints(endpoint_keys(rows))
        state = vac.endpoint_state(render, capture)
        if state == "missing" and self.cable_available:
            try:
                if vac.driver_registered():
                    state = "registered"
            except OSError:
                state = "error"
        return rows, state

    def refresh_devices(self):
        if self.exiting or self.suspend_active:
            return
        if (self.requested or self.busy_mode or self.cable_event or self.modal_active
                or (self.settings_dialog and self.settings_dialog.profiles.recording)):
            self.pending_refresh = True
            return
        self.pending_refresh = False
        self.device_generation += 1
        self.devices_checking = True
        self.guard_controls()
        self.worker.run(("devices", self.device_generation), self.probe_devices)

    def notify_change(self):
        if not self.exiting:
            if hasattr(self.engine, "devices_changed"):
                self.engine.devices_changed()
            self.refresh_timer.start(1200)

    def suspended(self):
        self.suspend_active = True
        self.resume_requested |= self.requested
        if self.requested:
            self.stop()

    def resumed(self):
        self.suspend_active = False
        self.refresh_timer.start(1800)

    def reference_path(self, profile_key=None):
        p = self.profiles.get(self.profile.currentData() if profile_key is None else profile_key)
        return self.profiles.path(p.key, p.takes[0].key) if p and p.takes else None

    def reference_blocker(self):
        path = self.reference_path()
        if path is None:
            if self.is_native48:
                return "관리에서 48 kHz 프로필을 등록하거나 선택하세요."
            return "음성 프로필을 선택하거나 관리에서 내 목소리를 등록하세요."
        if not file_available(path):
            return "등록 음성 파일을 찾을 수 없어요. 프로필 관리에서 음성을 다시 등록하세요."
        return ""

    def references(self):
        reason = self.reference_blocker()
        if reason:
            raise ValueError(reason)
        return [self.reference_path()]

    def refresh_profiles(self, desired=None):
        key = desired if desired is not None else self.active_profile
        entries = [(p.name + ("" if p.takes else " · 미등록"), p.key)
                   for p in self.profiles.items]
        add_combo(self.profile, [("프로필 선택", "")] + entries, key)
        self.selection_changed()

    def selected_input(self):
        d = self.device_map.get(self.input.currentData())
        if not self.devices_failed and d and d.inputs > 0 and not VIRTUAL.search(d.name):
            return d
        return None

    def selected_output(self):
        d = self.device_map.get(self.output.currentData())
        if not self.devices_failed and d and vac.is_render(d):
            return d
        return None

    def output_index(self):
        dev = self.selected_output()
        return dev.index if dev else None

    def preview_device(self, key):
        d = self.device_map.get(key)
        if (not self.devices_checking and not self.devices_failed and d and d.outputs > 0
                and not VIRTUAL.search(d.name) and d.index != self.output_index()):
            return d
        return None

    def preview_options(self):
        physical = [(d.name, k) for k, d in self.device_map.items()
                    if self.preview_device(k) is not None]
        return [("실제 헤드폰/스피커 선택", "")] + physical

    def save(self):
        try:
            self.settings.save(self.settings_path)
        except (OSError, ValueError) as exc:
            self.last_ui_error = f"설정을 저장할 수 없어요: {exc}"

    def selection_changed(self, *_):
        if self.input.count():
            sel = self.input.currentData()
            if sel is not None:
                self.settings.input_device = sel
        if self.output.count():
            sel = self.output.currentData()
            if sel is not None:
                self.settings.output_device = sel
        if self.profile.count():
            if self.is_native48:
                self.settings.profile48 = self.profile.currentData() or ""
            else:
                self.settings.profile = self.profile.currentData() or ""
        key = self.preset.currentData()
        if key in PRESET_NAMES:
            if key == "custom" and not self.settings.active_options.get("custom"):
                self.settings.active_options["custom"] = asdict(self.config(include_legacy=True))
            self.settings = self.settings.processing(preset=key)
        self.refresh_preset_hint()
        self.check_models()
        if self.model_event is None:
            self.refresh_model_panel()
        self.guard_controls()
        self.save()

    @property
    def presets(self):
        return api.NATIVE_PRESETS if self.is_native48 else api.PRESETS

    def config(self, preset=None, *, include_legacy=False, native=None):
        native = self.is_native48 if native is None else native
        settings = self.settings if native == self.is_native48 else replace(
            self.settings, voice_model="native48" if native else "voxlock16")
        presets = api.NATIVE_PRESETS if native else api.PRESETS
        key = preset or settings.active_preset
        base = replace(presets.get(key, presets["balanced"]), noise_model=settings.active_noise)
        if settings.active_options.get("cable_short_period_default") is True:
            base = replace(base, short_output_period=True)
        custom = settings.active_options.get(key, {})
        if not isinstance(custom, dict):
            return base
        validated = {}
        checks = {
            "precision": lambda v: isinstance(v, str) and v in {"int8", "int8-full", "fp16", "fp32"},
            "device": lambda v: isinstance(v, str) and v in {"auto", "cpu", "gpu"},
            "threads": lambda v: type(v) is int and 1 <= v <= 8,
            "chunk_ms": lambda v: type(v) is int and v in (8, 16, 24, 32, 40, 48),
            "buffer_ms": lambda v: type(v) is int and 0 <= v <= 60,
            "input_gain_db": lambda v: type(v) in (int, float) and -24 <= v <= 18,
            "output_gain_db": lambda v: type(v) in (int, float) and -24 <= v <= 18,
            "clarity": lambda v: type(v) is bool,
            "short_output_period": lambda v: type(v) is bool,
            "low_latency_denoise": lambda v: type(v) is bool,
            "denoise": lambda v: type(v) is bool,
            "prewarm": lambda v: type(v) is bool,
        }
        for k, fn in checks.items():
            if (key == "custom" or include_legacy or k == "precision") and k in custom and fn(custom[k]):
                validated[k] = custom[k]
        if native and validated.get("device") == "gpu":
            validated["device"] = "cpu"
        return replace(base, **validated)

    def refresh_preset_hint(self):
        cfg = self.config()
        desc = f"{cfg.precision.upper()} · {cfg.chunk_ms}ms 청크 + {cfg.buffer_ms}ms 추가 버퍼"
        if cfg.use_low_latency_denoise:
            desc += " · 저지연 음성 분리"
        elif cfg.denoise:
            desc += " · DeepFilterNet3 켬"
        if cfg.prewarm:
            desc += ' · 등록 음성으로 준비'
        if self.settings.active_preset == "custom":
            desc += " · 사용자 설정"
        if self.is_native48:
            desc = f"48 kHz · {desc}"
        self.preset_hint.setText(desc)
        self.preset.setToolTip(desc)
        self.preset_hint.setToolTip('배경 억제를 우선해 조용한 첫 음절이 약해질 수 있어요.' if cfg.prewarm else '')
        profile = self.profiles.get(self.profile.currentData())
        if not profile or not profile.takes:
            self.profile_hint.setText("관리에서 48 kHz 음성을 새로 등록하세요." if self.is_native48 else "혼자 말한 음성을 등록하면 켤 수 있어요.")
        else:
            self.profile_hint.setText(f"등록 음성 · {profile.takes[0].label}")

    def inference_blocker(self):
        if not self.model_ready():
            if self.is_native48:
                return "설정 → 음성 처리에서 48 kHz 모델을 다운로드하세요."
            if self.model_event is not None:
                return ("모델 다운로드가 끝날 때까지 기다려 주세요." if self.model_online
                        else "분리 모델을 확인하고 있어요.")
            return "설정 → 음성 처리에서 분리 모델을 설치하세요."
        if self.noise_event is not None:
            return "DeepFilterNet3 모델 선택이 끝날 때까지 기다려 주세요."
        if self.config().denoise and not self.noise_store.installed(self.settings.active_noise):
            return "설정 → 음성 처리에서 DeepFilterNet3 모델을 설치하거나 마이크 소음 억제를 끄세요."
        if self.config().device == "gpu" and not self.gpu:
            if not self.gpu_checked:
                return "GPU 추론을 사용할 수 있는지 확인하고 있어요."
            return "DirectML이 감지되지 않았어요. 추론 엔진에서 Auto 또는 CPU를 선택하세요."
        return ""

    def device_blocker(self):
        if self.devices_checking:
            return "오디오 장치를 확인하고 있어요."
        if self.devices_failed:
            return "오디오 장치를 확인하지 못했어요. 새로고침을 눌러 주세요."
        return ""

    def input_blocker(self):
        mic = self.selected_input()
        if self.is_native48 and mic and mic.rate and mic.rate < api.RATE:
            return "Windows에서 마이크 형식을 48 kHz로 설정하고 새로고침하세요."
        return self.device_blocker() or ("" if self.selected_input() else
                                       "마이크를 연결하고 입력 마이크에서 선택하세요.")

    def output_blocker(self):
        if self.cable_event is not None:
            return "가상 마이크 설치가 끝날 때까지 기다려 주세요."
        out = self.selected_output()
        if out:
            if not vac.endpoints(self.device_map)[1]:
                return "VAC 가상 마이크의 녹음 장치가 연결되지 않았어요. Windows 소리 설정을 확인하세요."
            return ""
        if self.cable_restart_required:
            return "가상 마이크를 사용하려면 PC를 다시 시작하세요."
        if out or self.cable_state == "registered":
            return "가상 마이크가 연결되지 않았어요. 설정 → 음성 처리에서 상태를 확인하세요."
        if any(vac.is_render(d) for d in self.device_map.values()):
            return "연결된 장치를 가상 출력에서 선택하세요."
        return "설정 → 음성 처리에서 가상 마이크를 준비하세요."

    def live_blocker(self):
        return (self.inference_blocker() or self.input_blocker()
                or self.reference_blocker() or self.output_blocker())

    def mic_test_blocker(self, state):
        if self.requested or state == "running":
            return "" if state == "running" else "실시간 분리 상태가 안정될 때까지 기다려 주세요."
        if self.busy_mode:
            return "실시간 분리가 완전히 중지될 때까지 기다려 주세요."
        return self.inference_blocker() or self.input_blocker() or self.reference_blocker()

    def file_test_blocker(self):
        if self.requested or self.busy_mode:
            return "실시간 분리를 끈 뒤 파일 테스트를 실행하세요."
        return self.inference_blocker()

    def refresh_action_readiness(self, state=None):
        state = self.engine.status().get("state") if state is None else state
        self.last_live_state = state
        locked = self.exiting or self.modal_active or self.settings_dialog is not None
        live = "" if self.requested or self.busy_mode or self.resume_requested else self.live_blocker()
        mic, file = self.mic_test_blocker(state), self.file_test_blocker()
        can_toggle = not locked and self.busy_mode != "stopping" and (self.requested or not live)
        self.toggle.setEnabled(can_toggle)
        self.mic_test.setEnabled(not locked and not mic)
        self.file_test.setEnabled(not locked and not file)
        for button, reason in ((self.toggle, live), (self.mic_test, mic), (self.file_test, file)):
            if button.toolTip() != reason:
                button.setToolTip(reason)
            button.setAccessibleDescription(reason)
        show_hint(self.live_hint, live)
        if mic and mic == file:
            tests = f"테스트: {mic}"
        else:
            tests = "\n".join(f"{label}: {reason}" for label, reason in
                              (("마이크", mic), ("파일", file)) if reason)
        show_hint(self.tests_hint, tests)
        if hasattr(self, "tray_toggle"):
            self.tray_toggle.setEnabled(can_toggle)
        if hasattr(self, "shortcut"):
            self.shortcut.setEnabled(can_toggle and not self.hooks.hotkey)
        if self.model_event is None and self.model_panel.isHidden() != self.model_ready():
            self.refresh_model_panel()
        self.fit_main_layout()

    def event(self, event):
        handled = super().event(event)
        if event.type() == QEvent.Type.LayoutRequest and hasattr(self, "poll"):
            self.fit_main_layout()
        return handled

    def fit_main_layout(self):
        # Follow content changes until the user chooses a window height.
        if self.isMaximized() or self.height() != self._auto_height:
            return
        panel = self.main_scroll.widget()
        layout = panel.layout()
        desired = max(620, layout.heightForWidth(self.width()), panel.minimumSizeHint().height())
        available = self.screen().availableGeometry().height()
        frame = max(0, self.frameGeometry().height() - self.height())
        height = max(self.minimumHeight(), min(desired, available - max(frame, 40)))
        if height != self.height():
            self._auto_height = height
            self.resize(self.width(), height)

    def guard_controls(self):
        busy = self.requested or bool(self.busy_mode)
        self.settings_btn.setEnabled(not busy)
        for w in (self.input, self.output, self.profile, self.profile_btn):
            w.setEnabled(not busy)
        self.refresh_btn.setEnabled(not busy and not self.devices_checking and self.cable_event is None)
        self.preset.setEnabled(not busy and not self.model_online)
        self.refresh_action_readiness()
        self.sync_settings()

    def edit_profiles(self):
        self.open_settings("profiles")

    def _run_modal(self, callback):
        self.modal_active = True
        self.guard_controls()
        try:
            callback()
        finally:
            self.modal_active = False
            self.guard_controls()
            if self.pending_refresh and not self.requested:
                self.notify_change()

    def test_mic(self):
        if not (self.exiting or self.modal_active or self.settings_dialog is not None
                or self.mic_test_blocker(self.engine.status().get("state"))):
            self._run_modal(lambda: TestDialog(self, "mic").exec())
        else:
            self.refresh_action_readiness()

    def test_file(self):
        if not (self.exiting or self.modal_active or self.settings_dialog is not None or self.file_test_blocker()):
            self._run_modal(lambda: TestDialog(self, "file").exec())
        else:
            self.refresh_action_readiness()

    def toggle_run(self):
        if self.exiting or self.modal_active or self.settings_dialog is not None:
            return
        if self.resume_requested and not self.requested:
            self.resume_requested = False
            self.guard_controls()
            self.status_update()
            return
        if self.requested:
            self.resume_requested = False
            self.stop()
        elif not self.busy_mode:
            self.start()

    def start(self):
        if self.exiting or self.requested or self.busy_mode or self.modal_active or self.settings_dialog is not None:
            return
        if self.live_blocker():
            self.refresh_action_readiness()
            return
        try:
            inp, out = self.selected_input(), self.selected_output()
            refs = self.references()
            cfg = self.config()
        except (ValueError, OSError) as exc:
            self.last_ui_error = str(exc)
            self.refresh_action_readiness()
            self.status_update()
            return
        self.generation += 1
        gen = self.generation
        self.last_ui_error = ""
        self.requested = True
        self.busy_mode = "starting"
        self.guard_controls()
        self.status_update()
        self.start_worker = self.worker.run(("start", gen), lambda: self.engine.start(
            inp.index, out.index, refs, cfg, expected=(inp.endpoint_id or inp.name, inp.api, out.name, out.api)))

    def stop(self):
        if self.busy_mode == "stopping":
            return
        self.generation += 1
        gen = self.generation
        self.requested = False
        self.busy_mode = "stopping"
        self.guard_controls()
        self.status_update()
        starting_thread = self.start_worker

        def end_session():
            self.engine.stop()
            if starting_thread is not None and starting_thread.is_alive():
                starting_thread.join(timeout=10)
                # Also covers stop immediately before the startup thread entered start().
                self.engine.stop()

        self.worker.run(("stop", gen), end_session)

    def on_job(self, marker, value, error):
        kind, gen = marker
        if self.exiting:
            return
        if kind == "models":
            if gen is not self.model_event:
                return
            target = self.model_precision
            pending, self.pending_model_dialog = self.pending_model_dialog, None
            if target == self.active_model():
                self.model_checked = target
            self.model_event = None
            self.model_online = False
            # Never show signed CDN URLs or request details in UI errors.
            if isinstance(error, Cancelled):
                self.model_error = "다운로드를 취소했어요."
            elif isinstance(error, (RuntimeError, ValueError)):
                self.model_error = str(error)
                if native48.is_key(target) and any(f"HTTP {code}" in self.model_error for code in (401, 403, 404)):
                    self.model_error += " Hugging Face 토큰과 저장소 읽기 권한을 확인하세요."
            elif error is not None:
                self.model_error = "모델을 저장하지 못했어요. 저장 공간과 연결을 확인해 주세요."
            else:
                self.model_error = ""
            if value and not gen.is_set():
                self.last_ui_error = ""
                if (pending and pending is self.settings_dialog and pending.current_page == "processing"
                        and pending.setup.selected_model() == target):
                    self.apply_model(target)
            if target == self.active_model() or self.model_checked != self.active_model():
                self.check_models()
            self.refresh_model_panel()
            self.guard_controls()
        elif kind == "noise":
            event, variant = gen
            if event is not self.noise_event:
                return
            self.noise_event = None
            if event.is_set() or isinstance(error, Cancelled):
                self.noise_note = "다운로드를 취소했어요."
            elif error or not value:
                self.noise_note = str(error) if isinstance(error, (ValueError, RuntimeError)) else "모델을 저장하지 못했어요. 다시 시도해 주세요."
            else:
                updated = self.settings.processing(noise_model=variant)
                try:
                    updated.save(self.settings_path)
                except OSError:
                    self.noise_note = "모델은 설치했지만 선택을 저장하지 못했어요."
                else:
                    self.settings = updated
                    self.noise_note = ""
            self.refresh_preset_hint()
            self.sync_settings()
            self.guard_controls()
        elif kind == "cable":
            if gen is not self.cable_event:
                return
            self.cable_event = None
            if error is None:
                if value in ("ready", "registered", "reboot"):
                    self.cable_settings_note = "Windows의 기존 기본 장치를 유지합니다."
                    try:
                        self.enable_installed_output_period()
                    except (OSError, ValueError):
                        self.cable_settings_note += " VoxDesk의 짧은 출력 주기 설정을 저장하지 못했어요."
            if isinstance(error, vac.Cancelled):
                self.cable_note = "VAC Lite 설치를 취소했어요."
            elif isinstance(error, (RuntimeError, ValueError)):
                self.cable_note = str(error)
            elif error:
                self.cable_note = "VAC Lite를 설치하지 못했어요. 공식 페이지에서 수동 설치할 수 있어요."
            elif value == "present":
                self.cable_note = "이미 설치된 VAC를 찾았어요. 장치를 다시 확인할게요."
            elif value == "ready":
                self.cable_note = "VAC 장치를 확인했어요. 게임 마이크에서 Line 1을 선택하세요."
            elif value == "registered":
                self.cable_state = "registered"
                self.cable_note = "드라이버를 등록했어요. 현재 세션에서 가상 장치를 사용할 수 있는지 Windows 소리 설정에서 확인해 주세요."
            elif value == "reboot":
                self.cable_restart_required = True
                self.cable_state = "registered"
                self.cable_note = "설치 프로그램이 종료됐지만 가상 마이크가 아직 준비되지 않았어요. PC를 재부팅한 뒤 확인해 주세요."
            else:
                self.cable_note = "설치가 끝났지만 장치를 확인하지 못했어요. PC를 재부팅하거나 공식 페이지에서 수동 설치해 주세요."
            self.guard_controls()
            self.refresh_devices()
        elif kind == "gpu":
            self.gpu = bool(value)
            self.gpu_checked = True
            self.guard_controls()
            if self.settings_dialog is not None:
                combo = self.settings_dialog.preferences.dev
                if combo.findData("gpu") >= 0:
                    combo.setItemText(combo.findData("gpu"), "GPU (DirectML)" if self.gpu else "GPU (DirectML · 미감지)")
        elif kind == "devices":
            if gen != self.device_generation:
                return
            self.devices_checking = False
            self.devices_failed = error is not None
            if error:
                self.cable_state = "error"
                if self.resume_requested:
                    self.refresh_timer.start(3000)
                self.last_ui_error = f"장치를 찾지 못했어요: {error}"
                self.guard_controls()
                self.status_update()
                return
            rows, self.cable_state = value
            if self.cable_state == "ready":
                self.cable_restart_required = False
                self.cable_note = ""
            elif self.cable_state == "missing" and self.cable_restart_required:
                self.cable_state = "registered"
            self.device_map = endpoint_keys(rows)
            ins = [(d.name, k) for k, d in self.device_map.items() if d.inputs > 0 and not VIRTUAL.search(d.name)]
            outs = [(f"{d.name} · WDM-KS" if "WDM-KS" in d.api.upper() else d.name, k)
                    for k, d in self.device_map.items() if vac.is_render(d)]
            outs.sort(key=lambda row: (not vac.is_ks_render(self.device_map[row[1]]), row[0].casefold()))
            in_prev = self.settings.input_device
            if in_prev and in_prev not in self.device_map:
                legacy = endpoint_keys(rows, legacy=True).get(in_prev)
                if legacy and legacy.endpoint_id and sum(
                    d.name == legacy.name and d.api == legacy.api and d.inputs == legacy.inputs
                    for d in rows
                ) == 1:
                    in_prev = "endpoint:" + legacy.endpoint_id
            out_prev = self.settings.output_device
            preferred_in = in_prev if in_prev else (ins[0][1] if ins else "")
            render, capture = vac.endpoints(self.device_map)
            preferred_out = out_prev
            if not preferred_out and vac.endpoint_state(render, capture) == "ready":
                ks = [key for key, device in self.device_map.items() if vac.is_ks_render(device)]
                preferred_out = ks[0] if len(ks) == 1 else render[0]
            add_combo(self.input, [("실제 마이크 선택", "")] + ins, preferred_in)
            add_combo(self.output, [(("가상 출력 선택" if outs else "VAC 설치 후 새로고침"), "")] + outs,
                      preferred_out)
            # Retain a missing saved selection; do not silently select a different endpoint.
            if self.input.currentData():
                self.settings.input_device = self.input.currentData()
            if self.output.currentData():
                self.settings.output_device = self.output.currentData()
            if self.last_ui_error.startswith("장치를 찾지"):
                self.last_ui_error = ""
            self.save()
            self.guard_controls()
            if (self.resume_requested and not self.suspend_active and not self.requested and not self.busy_mode
                    and self.settings_dialog is None and not self.modal_active):
                if not self.live_blocker():
                    self.start()
                else:
                    self.refresh_timer.start(3000)
        elif gen == self.generation and kind == "start":
            if self.resume_requested and error and self.engine.status().get("fault_code") in (20, 21):
                self.refresh_timer.start(3000)
            else:
                self.resume_requested = False
            self.busy_mode = ""
            if error:
                self.requested = False
                self.last_ui_error = str(error)
            self.guard_controls()
        elif gen == self.generation and kind == "stop":
            self.busy_mode = ""
            if error:
                self.last_ui_error = str(error)
            self.guard_controls()
            if self.pending_refresh or self.resume_requested:
                self.refresh_devices()
        self.status_update()

    def open_audio_logs(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        try:
            self.audio_debug.directory.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.audio_debug.directory)))
        except OSError as exc:
            say_error(self, exc)

    def toggle_audio_debug(self, enabled):
        try:
            self.audio_debug.enable(enabled)
        except OSError as exc:
            with QSignalBlocker(self.debug_action):
                self.debug_action.setChecked(self.audio_debug.enabled)
            say_error(self, exc)
            return
        if hasattr(self.engine, "set_debug"):
            self.engine.set_debug(enabled)

    def status_update(self):
        s = self.engine.status()
        if self.audio_debug.enabled:
            try:
                self.audio_debug.sample(s, self.engine, self.config)
            except (OSError, ValueError) as exc:
                self.audio_debug.enabled = False
                with QSignalBlocker(self.debug_action):
                    self.debug_action.setChecked(False)
                if hasattr(self.engine, "set_debug"):
                    self.engine.set_debug(False)
                self.last_ui_error = f"진단 로그 쓰기 실패: {exc}"
        status = s.get("state", "stopped")
        if self.busy_mode == "starting":
            status = "starting"
        if self.busy_mode == "stopping":
            status = "stopping"
        if status == "error" and not self.busy_mode and self.requested:
            self.requested = False
            self.guard_controls()
            if self.pending_refresh:
                self.refresh_devices()
        if status != self.last_live_state:
            self.refresh_action_readiness(status)
        table = {"stopped": "중지", "starting": "준비 중", "stopping": "중지 중",
                 "running": "분리 중", "recovering": "복구 중", "error": "음소거 · 오류"}
        label = table.get(status, "준비")
        if self.state.text() != "● " + label:
            self.state.setText("● " + label)
            self.state.setProperty("tone", "running" if status == "running" else
                                   "warning" if status in {"starting", "recovering", "error"} else "idle")
            self.state.style().unpolish(self.state)
            self.state.style().polish(self.state)
            self.tray.setToolTip("VoxDesk · " + label)
        if not self.requested and status not in {"stopping", "recovering", "error"}:
            status = "stopped"
        for meter, key in ((self.in_meter, "input_db"), (self.out_meter, "output_db")):
            v = float(s.get(key, -60) or -60) if s.get(key) != 0 else 0
            level = min(100, max(0, int((v + 60) * 100 / 60))) if np.isfinite(v) else 0
            meter.setValue(level if status in {"running", "starting"} else 0)
        latency = s.get("latency_ms")
        delay = f"{latency:.0f} ms 추정" if latency is not None and status == "running" and np.isfinite(latency) else "—"
        prov = str(s.get("provider") or "—")
        shown_provider = {"CPUExecutionProvider": "CPU", "DmlExecutionProvider": "DirectML"}.get(prov, prov)
        capture = s.get("capture") or {}
        input_label = ""
        if capture.get("period_frames"):
            input_label = f"  ·  마이크 공유 {capture['period_frames']/48:g} ms"
        self.timing.setText(f"지연 {delay}  ·  {shown_provider}  ·  {self.config().precision.upper()}{input_label}"
                            if status == "running" else "지연 —  ·  추론 엔진 대기")
        self.timing.setToolTip("마이크가 미래 시각을 보고해 콜백 도착 시각과 블록 길이로 입력 시각을 추정했어요. 가상 케이블 수신 지연은 별도예요."
                               if s.get("capture_clock_ahead") else
                               "입력과 출력 장치의 콜백 시각으로 추정한 값입니다. 케이블 수신 지연은 별도예요.")
        inp, out = self.selected_input(), self.selected_output()
        for combo, device in ((self.input, inp), (self.output, out)):
            label = device.name if device else ""
            if combo.toolTip() != label:
                combo.setToolTip(label)
        self.route_hint.setText("내 마이크  →  음성 분리  →  가상 마이크" if inp and out else
                                "내 마이크  →  음성 분리  →  출력 연결 필요")
        if out and vac.is_render(out):
            self.route_detail.setText("Discord·게임 입력에서 Line 1 (Virtual Audio Cable)을 선택하세요.")
        else:
            self.route_detail.setText("설정 → 음성 처리에서 가상 마이크를 준비하세요. 파일 테스트에는 필요 없어요.")
        error = self.last_ui_error or (s.get("error") if status in {"error", "recovering"} else "")
        hints = {"running": "등록한 화자를 분리 중이에요. 원본 자동 우회 없음.",
                 "starting": "모델과 오디오를 준비 중이에요. 아직 송출하지 않아요.",
                 "stopping": "출력을 음소거하고 장치를 닫는 중이에요.",
                 "recovering": "음성 분리를 복구하는 중이에요. 출력은 음소거예요.",
                 "error": "문제가 있어 출력이 음소거됐어요. 장치를 확인해 주세요.",
                 "stopped": "분리가 꺼져 있어요. 가상 장치로 송출하지 않아요."}
        notice = (s.get("notice") or "") if status == "running" else ""
        if notice:
            hints["running"] = "DirectML에서 CPU 분리로 전환했어요." if notice.startswith("DirectML → CPU") else notice
        if status == "running" and s.get("overloaded"):
            hints["running"] += "  ·  지속적인 연산 부하로 입력 일부가 누락되고 있어요."
            if s.get("provider") == "CPUExecutionProvider":
                hints["running"] += " 게임이나 백그라운드 작업의 CPU 부하를 낮춰 주세요."
        losses = (
            ("capture_overflows", "마이크 오버플로", "회"),
            ("input_discarded", "입력 큐 폐기", "샘플"),
            ("output_discarded", "출력 폐기", "샘플"),
            ("underruns", "앱 출력 부족", "회"),
            ("output_underflows", "장치 출력 부족", "회"),
        )
        if status == "running":
            details = [f"{label} {s[key]:,}{unit}" for key, label, unit in losses if s.get(key)]
            if details:
                hints["running"] += "  ·  " + " · ".join(details)
        if self.statusline.toolTip() != notice:
            self.statusline.setToolTip(notice)
        self.statusline.setText(str(error) if error else hints.get(status, hints["stopped"]))
        name = "음성 분리 끄기" if self.requested else "음성 분리 켜기"
        if self.resume_requested and not self.requested:
            name = "자동 재개 취소"
        if self.busy_mode == "starting":
            name = "시작 취소"
        self.toggle.setText(name)
        live = status == "running"
        if self.toggle.property("live") != live:
            self.toggle.setProperty("live", live)
            self.toggle.style().unpolish(self.toggle)
            self.toggle.style().polish(self.toggle)
            self.monitor_card.setProperty("live", live)
            self.monitor_card.style().unpolish(self.monitor_card)
            self.monitor_card.style().polish(self.monitor_card)
        self.tray_toggle.setText(name)

    def hideEvent(self, event):
        if hasattr(self, "poll"):
            self.poll.setInterval(500)
        super().hideEvent(event)

    def showEvent(self, event):
        if hasattr(self, "poll"):
            self.poll.setInterval(100)
            self.status_update()
        super().showEvent(event)

    def request_shutdown(self):
        if self.cable_event is not None:
            QMessageBox.information(self.settings_dialog or self, "VAC Lite 설치 중",
                                    "설치가 끝난 뒤 VoxDesk를 종료해 주세요.")
            return False
        self.shutdown()
        return True

    def closeEvent(self, event):
        if self.tray_usable and not self.exiting:
            event.ignore()
            self.hide()
        elif self.request_shutdown():
            event.accept()
        else:
            event.ignore()

    def shutdown(self):
        if self.exiting:
            return
        self.exiting = True
        if self.noise_event is not None:
            self.noise_event.set()
        if self.model_event is not None:
            self.model_event.set()
        if self.cable_event is not None:
            self.cable_event.set()
        self.poll.stop()
        self.readiness_timer.stop()
        self.refresh_timer.stop()
        self.hooks.unregister()
        self.tray.hide()
        self.requested = False
        self.save()
        try:
            self.engine.stop()
        finally:
            QApplication.instance().quit()


def run(argv=None, model_dir=None):
    parser = argparse.ArgumentParser(prog="VoxDesk", description="등록 화자 실시간 분리")
    parser.add_argument("--tray", action="store_true", help="트레이에서 시작하며 마이크는 자동 활성화하지 않음")
    parser.add_argument("--models", type=Path, default=model_dir)
    opts = parser.parse_args(argv)
    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setApplicationName("VoxDesk")
    app.setQuitOnLastWindowClosed(False)
    app.setStyle(QStyleFactory.create("Fusion"))
    load_ui_font(app)
    chosen_models = opts.models or Path(__file__).resolve().parent.parent / "models"
    root = data_dir()
    root.mkdir(parents=True, exist_ok=True)
    session_lock = QLockFile(str(root / "VoxDesk.lock"))
    if not session_lock.tryLock(100):
        if not opts.tray:
            QMessageBox.information(None, "VoxDesk", "이미 실행 중이에요. Windows 알림 영역에서 VoxDesk를 열어 주세요.")
        return 0
    from .upgrade import PREVIEW, prepare
    preview = root.with_name(PREVIEW) if sys.platform == "win32" and not os.environ.get("VOXDESK_DATA_DIR") else None
    preview_lock = None
    if preview and preview.is_dir():
        preview_lock = QLockFile(str(preview / "app.lock"))
        if not preview_lock.tryLock(100):
            if not opts.tray:
                QMessageBox.information(None, "VoxDesk", "이전 Fast 앱을 트레이에서 종료한 뒤 VoxDesk를 다시 실행하세요.")
            return 0
    try:
        prepare(root, preview)
        if preview is not None:
            from .settings import migrate_startup
            migrate_startup()
        window = MainWindow(chosen_models, settings_dir=root)
        apply_theme(app, window.settings.theme)
        app.aboutToQuit.connect(window.shutdown)
        if not opts.tray or not window.tray_usable:
            window.show()
        if not opts.tray:
            QTimer.singleShot(0, window.first_setup)
        return app.exec()
    finally:
        if preview_lock is not None:
            preview_lock.unlock()
        session_lock.unlock()
