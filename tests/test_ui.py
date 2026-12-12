from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
import threading
import time
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from voxdesk import engine as api
from voxdesk import ui
from voxdesk.profiles import ProfileStore, load_audio
from voxdesk.settings import Settings, startup_command


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, condition, timeout=2):
    end = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= end:
            raise AssertionError("Qt event did not arrive")
        app.processEvents()
        time.sleep(0.008)
    app.processEvents()


def audible():
    n = 4 * 16000
    i = np.arange(n)
    return (0.08 * np.sin(2 * np.pi * i * 151 / 16000)
            * ((i % 5040) < 3800)).astype(np.float32)


class FakeEngine:
    def __init__(self):
        self.started = []
        self.state = "stopped"
        self.enter = threading.Event()
        self.exit = threading.Event()
        self.delay = False
        self.stops = 0
        self.capture = False

    def start(self, i, o, refs, cfg, *, expected=None):
        self.started.append((i, o, refs, cfg, expected))
        self.enter.set()
        if self.delay:
            assert self.exit.wait(timeout=3)
        else:
            self.state = "running"

    def stop(self):
        self.stops += 1
        self.state = "stopped"
        self.exit.set()

    def status(self):
        return dict(state=self.state, provider="CPU", error="", latency_ms=37.0,
                    input_db=-13, output_db=-21)

    def begin_test(self, seconds=10):
        assert self.state == "running" and seconds == 10
        self.capture = True

    def end_test(self, token):
        self.capture = False
        return np.full(48_000, .03, np.float32), np.full(48_000, .02, np.float32)


@pytest.fixture
def desk(monkeypatch, tmp_path, app):
    e = FakeEngine()
    microphone = api.Device(11, "Microphone (Blue USB)", 1, 0, "Windows WASAPI", 48000)
    fake_mic = api.Device(12, "Line 1 (Virtual Audio Cable)", 2, 0, "Windows WASAPI", 48000)
    speaker = api.Device(13, "Headphones (Realtek)", 0, 2, "Windows WASAPI", 48000)
    cable = api.Device(14, "Line 1 (Virtual Audio Cable)", 0, 2, "Windows WASAPI", 48000)
    rows = [microphone, fake_mic, speaker, cable]
    monkeypatch.setattr(api, "devices", lambda **_: rows[:])
    monkeypatch.setattr(api, "gpu_available", lambda: False)
    Settings(preset="balanced").save(tmp_path / "settings.json")
    w = ui.MainWindow(Path("/models"), settings_dir=tmp_path, engine=e,
                      model_store=SimpleNamespace(root=Path("/models"), ready=lambda _: True,
                                                  prepare=lambda *a, **kw: True))
    w.show()
    wait(app, lambda: w.selected_output() is not None)
    yield w, e, rows
    w.poll.stop()
    w.readiness_timer.stop()
    w.refresh_timer.stop()
    w.hooks.unregister()
    if not w.exiting:
        e.stop()
    w.hide()
    w.deleteLater()
    app.processEvents()


def register(desk):
    w, e, _rows = desk
    pid = w.profiles.create("게임용")
    t1 = w.profiles.replace_voice(pid, "내 목소리", audible())
    w.refresh_profiles(pid)
    return pid, t1


def test_profiles_keep_single_active_voice_and_recover_legacy_files(tmp_path, monkeypatch):
    from dataclasses import asdict
    from voxdesk.settings import json_write
    s = ProfileStore(tmp_path)
    key = s.create("  병준  게임 ")
    ok = s.replace_voice(key, "sample", audible())
    for sample in (np.zeros(1000, np.float32), np.zeros(4 * 16000, np.float32)):
        with pytest.raises(ValueError):
            s.replace_voice(key, "invalid", sample)
        assert s.selected_take(key).key == ok.key
    other = s.replace_voice(key, "second", audible() / 2)
    current = ProfileStore(tmp_path)
    assert current.selected_take(key) == other
    assert current.get(key).archived == (ok.key,)
    assert current.path(key, ok.key).is_file()
    def fail(*_):
        raise OSError("write failed")
    with monkeypatch.context() as broken:
        broken.setattr(current, "_save", fail)
        with pytest.raises(OSError):
            current.replace_voice(key, "failed write", audible())
    assert set(current.path(key, other.key).parent.glob("*.wav")) == {
        current.path(key, ok.key), current.path(key, other.key)}
    assert ProfileStore(tmp_path).selected_take(key) == other
    for pin, winner in ((other.key, other), ("", ok)):
        json_write(s.index, [{"key": key, "name": "병준 게임",
                              "takes": [asdict(ok), asdict(other)], "selected": pin}])
        remembered = ProfileStore(tmp_path)
        assert remembered.get(key).name == "병준 게임"
        assert remembered.get(key).takes == (winner,)
        assert len(remembered.reference(key)) == len(audible())
        assert remembered.path(key, ok.key).is_file() and remembered.path(key, other.key).is_file()
    with pytest.raises(ValueError):
        remembered.path("../not_a_profile", ok.key)
    remembered.remove(key)
    assert not remembered.path(key, ok.key).exists() and not remembered.path(key, other.key).exists()


def test_no_automatic_capture_and_start_with_stable_route(desk, app, tmp_path):
    w, e, _ = desk
    p, t1 = register(desk)
    assert not e.started
    assert w.out_meter.value() == 0
    assert w.selected_input().index == 11
    assert w.selected_output().index == 14
    assert len(w.preview_options()) == 2 and "Headphones" in w.preview_options()[1][0]
    assert w.references() == [w.profiles.path(p, t1.key)]
    w.toggle.click()
    wait(app, lambda: "분리 중" in w.state.text())
    assert e.started[0][:2] == (11, 14)
    assert e.started[0][4] == ("Microphone (Blue USB)", "Windows WASAPI",
                                "Line 1 (Virtual Audio Cable)", "Windows WASAPI")
    assert "37 ms" in w.timing.text()
    assert w.in_meter.value() != 0
    w.toggle.click()
    wait(app, lambda: not w.busy_mode)
    assert not w.requested
    assert w.out_meter.value() == 0
    remembered = Settings.load(tmp_path / "settings.json")
    assert remembered.profile == p
    assert "enabled" not in (tmp_path / "settings.json").read_text()


def test_cancel_start_ignores_late_completion(desk, app):
    w, e, _ = desk
    register(desk)
    e.delay = True
    w.toggle.click()
    wait(app, e.enter.is_set)
    w.toggle.click()
    wait(app, lambda: not w.busy_mode)
    assert not w.requested
    assert e.stops >= 1 and e.state == "stopped"
    assert "중지" in w.state.text()


def test_hotplug_never_silently_selects_replacement(desk, app):
    w, e, rows = desk
    original = w.settings.input_device
    rows[0] = api.Device(11, "Replacement device", 1, 0, "Windows WASAPI", 48000)
    w.refresh_devices()
    wait(app, lambda: w.selected_input() is None)
    assert w.settings.input_device == original
    w.toggle.click()
    assert not e.started and not w.toggle.isEnabled()
    assert "입력 마이크" in w.live_hint.text()


def test_preview_rejects_any_configured_output_and_virtual_names(desk):
    w, e, rows = desk
    preview = ui.Playback()
    with pytest.raises(ValueError):
        preview.prepare(audible(), 16000, rows[3])
    with pytest.raises(ValueError):
        preview.prepare(audible(), 16000, rows[2], forbidden=13)
    assert callable(preview.prepare(audible(), 16000, rows[2], forbidden=14))


def test_file_compare_and_live_mic_use_distinct_paths(desk, app, monkeypatch, tmp_path):
    w, e, _ = desk
    p, *_ = register(desk)
    mock = Mock(return_value=(audible(), audible() / 2))
    monkeypatch.setattr(api, "file_separate", mock)
    file = ui.TestDialog(w, "file")
    mix = tmp_path / "mix.wav"
    mix.touch()
    file.mixture_path = mix
    file.start()
    wait(app, lambda: file.raw is not None)
    assert mock.called
    assert mock.call_args.args[0] == mix
    assert mock.call_args.args[1] == w.references()
    assert file.sr == 48000 and file.play_raw.isEnabled()
    file.reject()
    e.state = "running"
    mic = ui.TestDialog(w, "mic")
    mic.start()
    assert e.capture
    mic.finish_live()
    wait(app, lambda: mic.raw is not None)
    assert not e.capture and mic.raw.shape == (48000,) and mic.sr == 48000
    assert mock.call_count == 1
    mic.reject()


def test_invalid_persisted_config_and_startup_escaping(desk, monkeypatch, tmp_path):
    w, e, _ = desk
    w.settings.preset = "custom"
    w.settings.advanced["custom"] = {"threads": 9999, "buffer_ms": -3, "precision": "doesntexist",
                                       "device": "nvidia", "input_gain_db": float("nan"),
                                       "output_gain_db": 6.0, "denoise": "on"}
    cfg = w.config()
    assert cfg.threads == api.PRESETS["balanced"].threads
    assert cfg.output_gain_db == 6.0
    assert cfg.input_gain_db == api.PRESETS["balanced"].input_gain_db
    launcher = tmp_path / "My App" / "VoxDesk.exe"
    launcher.parent.mkdir()
    launcher.touch()
    monkeypatch.setenv("VOXDESK_LAUNCHER", str(launcher))
    assert startup_command() == f'"{launcher}" --tray'


def test_new_inputs_invalidate_old_file_comparison(desk, app, monkeypatch, tmp_path):
    w, _, _ = desk
    register(desk)
    monkeypatch.setattr(api, "file_separate", lambda *args, **kwargs: (audible(), audible() / 2))
    d = ui.TestDialog(w, "file")
    d.mixture_path = tmp_path / "first.wav"
    d.mixture_path.touch()
    d.start()
    wait(app, lambda: d.raw is not None)
    assert d.save.isEnabled()
    monkeypatch.setattr(ui.QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(tmp_path / "second.wav"), ""))
    d.choose_mix()
    assert not d.save.isEnabled()
    assert not d.play_raw.isEnabled()
    assert d.mixture_path.name == "second.wav"
    d.reject()


def test_korean_onnx_file_test_end_to_end(desk, app, monkeypatch, tmp_path):
    models = os.environ.get("VOXDESK_UI_TEST_MODELS")
    sample = os.environ.get("VOXDESK_UI_TEST_KO_SAMPLE")
    mixture = os.environ.get("VOXDESK_UI_TEST_KO_MIX")
    if not all((models, sample, mixture)):
        pytest.skip("set VOXDESK_UI_TEST_MODELS, VOXDESK_UI_TEST_KO_SAMPLE and VOXDESK_UI_TEST_KO_MIX")
    w, _, _ = desk
    w.model_dir = Path(models)
    pid = w.profiles.create("한국어 실험")
    w.profiles.replace_voice(pid, "Korean stem", load_audio(Path(sample)))
    w.refresh_profiles(pid)
    d = ui.TestDialog(w, "file")
    d.mixture_path = Path(mixture)
    d.start()
    wait(app, lambda: not d.busy, timeout=65)
    assert d.raw is not None, d.status.text()
    assert len(d.raw) == len(d.clean) and np.isfinite(d.clean).all()
    assert np.std(d.clean) > .001 and np.std(d.raw - d.clean) > .001
    saved = tmp_path / "Korean-result.wav"
    monkeypatch.setattr(ui.QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(saved), ""))
    d.save_clean()
    assert saved.exists()
    import soundfile as sf
    saved_audio, rate = sf.read(saved, dtype="float32")
    assert rate == 48000
    np.testing.assert_allclose(saved_audio, d.clean, atol=.00004)
    d.reject()


def test_close_file_dialog_cancels_inference_and_ignores_late_result(desk, app, monkeypatch, tmp_path):
    w, _, _ = desk
    register(desk)
    started, stopped = threading.Event(), threading.Event()

    def simulate_file(*_, cancel, output_rate):
        started.set()
        for _ in range(300):
            if cancel():
                stopped.set()
                raise InterruptedError("cancelled")
            time.sleep(.005)
        raise AssertionError("cancel callback was never raised")

    monkeypatch.setattr(api, "file_separate", simulate_file)
    d = ui.TestDialog(w, "file")
    d.mixture_path = tmp_path / "first.wav"
    d.mixture_path.touch()
    d.start()
    wait(app, started.is_set)
    d.reject()
    wait(app, stopped.is_set)
    assert d.raw is None and d.clean is None


def test_first_run_download_button_and_offline_reopen(app, monkeypatch, tmp_path):
    import hashlib
    import io
    from voxdesk import model_store as ms

    payloads = {"enroll.onnx": b"enroll", "chunk_int8.onnx": b"weights"}
    monkeypatch.setattr(ms, "ASSETS", {
        name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in payloads.items()
    })
    monkeypatch.setattr(api, "devices", lambda **_: [])
    monkeypatch.setattr(api, "gpu_available", lambda: False)
    requests = []
    def fetch(url):
        name = url.split("/")[-1].split("?")[0]
        requests.append(name)
        return io.BytesIO(payloads[name])
    noise_name = ms.DF_FILES["standard"]
    payloads[noise_name] = b"optional noise model"
    monkeypatch.setattr(ms.DeepFilterStore, "assets", {noise_name: (
        len(payloads[noise_name]), hashlib.sha256(payloads[noise_name]).hexdigest())})
    root = tmp_path / "data"
    first = ms.ModelStore(root, fetch=fetch)
    second = ms.ModelStore(root, fetch=lambda _: pytest.fail("offline restart tried network"))
    for fresh, store in ((True, first), (False, second)):
        e = FakeEngine()
        w = ui.MainWindow(tmp_path / "no-bundled-model", settings_dir=root, engine=e, model_store=store)
        w.noise_store._fetch = fetch if fresh else lambda _: pytest.fail("unexpected noise download")
        w.show()
        wait(app, lambda: w.model_event is None)
        assert w.model_panel.isVisible() == fresh
        if fresh:
            assert not requests
            assert not w.file_test.isEnabled()
            assert not w.toggle.isEnabled()
            assert "분리 모델" in w.live_hint.text()
            app.processEvents()
            fields = [w.form.itemAt(i, ui.QFormLayout.ItemRole.FieldRole).widget()
                      for i in range(w.form.rowCount())]
            assert all(a.geometry().bottom() < b.geometry().top() for a, b in zip(fields, fields[1:]))
            w.toggle.click()
            assert not e.started
            assert w.model_button.text() == "모델 설정 열기"
            w.model_button.click()
            assert not requests
            w.settings_dialog.setup.model_btn.click()
            wait(app, lambda: w.model_event is None)
            assert requests == ["enroll.onnx", "chunk_int8.onnx"]
            assert not w.file_test.isEnabled() and "DeepFilterNet3" in w.inference_blocker()
            w.settings_dialog.setup.noise_btn.click()
            wait(app, lambda: w.noise_event is None)
            assert requests == ["enroll.onnx", "chunk_int8.onnx", noise_name]
            w.settings_dialog.done_btn.click()
        assert w.file_test.isEnabled()
        assert not e.started and not w.requested
        assert not w.model_panel.isVisible()
        w.poll.stop()
        w.readiness_timer.stop()
        w.refresh_timer.stop()
        w.hooks.unregister()
        w.hide()
        w.deleteLater()
        app.processEvents()


def test_setup_is_explicit_and_remembers_skip(desk, app, monkeypatch):
    from voxdesk import vac
    window, engine, _ = desk
    monkeypatch.setattr(vac, "install", lambda *a, **k: pytest.fail("ran automatically"))
    window.first_setup()
    assert window.settings_dialog.isVisible()
    assert window.settings_dialog.setup.cable_summary.text() == "VAC 연결됨"
    assert not window.settings_dialog.setup.cable_btn.isEnabled()
    assert not engine.started
    window.settings_dialog.done_btn.click()
    wait(app, lambda: window.settings_dialog is None)
    assert Settings.load(window.settings_path).setup_seen
    window.first_setup()
    assert window.settings_dialog is None
    window.settings_btn.click()
    assert window.settings_dialog.isVisible()
    assert window.settings_dialog.current_page == "general"
    window.settings_dialog.done_btn.click()


def test_setup_install_decline_then_explicit_install_and_detect(desk, app, monkeypatch):
    from voxdesk import vac
    window, engine, rows = desk
    original = rows[:]
    rows[:] = [rows[0], rows[2]]
    window.cable_available = True
    monkeypatch.setattr(vac, "driver_registered", lambda: False)
    window.refresh_devices()
    wait(app, lambda: window.cable_state == "missing")
    window.open_model_settings()
    dialog = window.settings_dialog.setup
    assert dialog.cable_btn.isEnabled()
    responses = iter([ui.QMessageBox.StandardButton.No, ui.QMessageBox.StandardButton.Yes])
    monkeypatch.setattr(ui.QMessageBox, "question", lambda *a, **k: next(responses))
    called = []
    def vendor(hwnd, **kw):
        assert hwnd
        called.append(hwnd)
        rows[:] = original
        return "reboot"
    monkeypatch.setattr(vac, "install", vendor)
    dialog.cable_btn.click()
    assert not called and window.cable_event is None
    dialog.cable_btn.click()
    wait(app, lambda: window.cable_state == "ready" and window.cable_event is None)
    assert len(called) == 1 and not dialog.cable_btn.isEnabled()
    assert window.selected_output().index == 14 and not engine.started
    dialog.window.settings_dialog.done_btn.click()


def test_setup_chooses_precision_and_downloads_only_that_one(app, monkeypatch, tmp_path):
    from voxdesk import model_store as ms
    import hashlib
    import io
    models = {n: n.encode() for n in ms.ASSETS}
    monkeypatch.setattr(ms, "ASSETS", {n: (len(v), hashlib.sha256(v).hexdigest()) for n, v in models.items()})
    monkeypatch.setattr(api, "devices", lambda **_: [])
    monkeypatch.setattr(api, "gpu_available", lambda: False)
    requested = []
    def fetch(url):
        n = url.split("/")[-1].split("?")[0]
        requested.append(n)
        return io.BytesIO(models[n])
    store = ms.ModelStore(tmp_path, fetch=fetch)
    engine = FakeEngine()
    w = ui.MainWindow(tmp_path / "not-here", settings_dir=tmp_path, engine=engine, model_store=store)
    w.show()
    w.first_setup()
    dialog = w.settings_dialog.setup
    wait(app, lambda: w.model_event is None)
    assert not requested
    dialog.precision.setCurrentIndex(dialog.precision.findData("fp16"))
    assert w.config().precision == "int8" and not requested
    dialog.model_btn.click()
    wait(app, lambda: w.model_event is None)
    assert requested == ["enroll_fp16.onnx", "chunk_fp16.onnx"] and w.model_ready()
    assert dialog.model_summary.text() == "FP16 사용 중"
    assert dialog.model_details.isHidden()
    saved = Settings.load(w.settings_path)
    assert saved.preset == "custom" and saved.advanced[saved.preset]["precision"] == "fp16"
    assert w.config().use_low_latency_denoise
    assert not engine.started
    dialog.window.settings_dialog.done_btn.click()
    w.poll.stop()
    w.readiness_timer.stop()
    w.refresh_timer.stop()
    w.hooks.unregister()
    w.hide()
    w.deleteLater()
    app.processEvents()


def test_ab_switch_uses_one_output_stream_without_restarting(monkeypatch):
    preview = ui.Playback()
    rate = 48000
    endpoint = api.Device(2, "Headphones", 0, 2, "Windows WASAPI", rate)
    frames = []
    opened = []
    class Sink:
        def __init__(self, **kwargs):
            opened.append(kwargs)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def write(self, audio):
            frames.append(float(audio[-1, 0]))
            if len(frames) == 1:
                preview.choose(1)
    monkeypatch.setattr(api, "_sd", lambda: SimpleNamespace(
        query_devices=lambda index: dict(name="Headphones"), OutputStream=Sink))
    x = np.full(3600, .1, np.float32)
    y = np.full(3600, .5, np.float32)
    preview.choose(0)
    preview.prepare(x, rate, endpoint, processed=y)()
    assert len(opened) == 1
    assert frames == pytest.approx([.1, .5, .5])
    assert preview.position == 1
    np.testing.assert_allclose(x, np.full(3600, .1))
    np.testing.assert_allclose(y, np.full(3600, .5))


def test_compare_dialog_segment_changes_selected_waveform(desk, app):
    w, _, _ = desk
    d = ui.TestDialog(w, "mic")
    rate = 48000
    d.result(("work", d.epochs), (np.full(rate, .4), np.full(rate, .2), rate), None)
    assert d.source_group.checkedId() == 1 and d.waveform.wave.max() == pytest.approx(.5)
    d.play_raw.click()
    assert d.preview.take == 0 and d.waveform.wave.max() == pytest.approx(1.)
    assert d.play_time.text() == "00:00 / 00:01"
    d.reject()


def test_bundled_pretendard_faces_and_hangul(app):
    from PySide6.QtGui import QFont, QFontDatabase, QFontInfo, QRawFont
    assert ui.load_ui_font(app)
    assert QFontInfo(app.font()).family() == "Pretendard"
    assert QFontInfo(app.font()).pixelSize() >= 14
    for weight in (QFont.Weight.Normal, QFont.Weight.DemiBold, QFont.Weight.Bold):
        font = QFont(app.font())
        font.setWeight(weight)
        raw = QRawFont.fromFont(font)
        assert raw.isValid() and raw.familyName() == "Pretendard"
        assert all(raw.supportsCharacter(code) for code in (ord("V"), ord("한"), ord("글"), ord("값")))
    styles = QFontDatabase.styles("Pretendard")
    assert "Regular" in styles and "Bold" in styles and "SemiBold" in styles


def test_main_controls_reachable_on_short_screen(desk, app):
    w, _, _ = desk
    ui.load_ui_font(app)
    ui.apply_theme(app, "dark")
    w.resize(520, 380)
    app.processEvents()
    assert w.height() == 380
    from PySide6.QtGui import QFontInfo
    assert QFontInfo(w.route_detail.font()).pixelSize() >= 13
    area = w.main_scroll
    assert area.verticalScrollBar().maximum() > 0
    assert area.horizontalScrollBar().maximum() == 0
    area.ensureWidgetVisible(w.file_test)
    assert area.viewport().rect().contains(w.file_test.mapTo(area.viewport(), w.file_test.rect().center()))


def test_settings_one_window_draft_and_shortcuts(desk, app, monkeypatch):
    w, e, _ = desk
    old = w.settings.theme
    w.settings_btn.click()
    hub = w.settings_dialog
    assert hub.isVisible() and hub.current_page == "general"
    prefs = hub.preferences
    prefs.dark.setCurrentIndex(prefs.dark.findData("dark" if old != "dark" else "light"))
    hub.nav["processing"].click()
    prefs.preset_select.setCurrentIndex(prefs.preset_select.findData("custom"))
    prefs.chunk.setCurrentIndex(prefs.chunk.findData(8))
    prefs.short_output_period.setChecked(True)
    w.edit_profiles()
    assert w.settings_dialog is hub and hub.current_page == "profiles"
    w.toggle_run()
    assert not e.started and w.settings.theme == old
    assert prefs.dirty() and hub.save_btn.isEnabled()
    monkeypatch.setattr(ui.QMessageBox, "question", lambda *a, **kw: ui.QMessageBox.StandardButton.No)
    hub.done_btn.click()
    assert w.settings_dialog is hub
    hub.save_btn.click()
    assert not prefs.dirty()
    assert w.settings.theme != old and w.config().chunk_ms == 8
    assert w.config().short_output_period is True
    assert Settings.load(w.settings_path).advanced["custom"]["chunk_ms"] == 8
    w.open_model_settings()
    assert w.settings_dialog is hub and hub.current_page == "processing"
    hub.done_btn.click()
    assert w.settings_dialog is None
    w.profile_btn.click()
    assert w.settings_dialog.current_page == "profiles"
    w.settings_dialog.reject()


def test_settings_model_selection_does_not_overwrite_unsaved_draft(desk, app, monkeypatch):
    w, _, _ = desk
    w.open_model_settings()
    hub = w.settings_dialog
    wait(app, lambda: w.model_event is None)
    prefs = hub.preferences
    prefs.dark.setCurrentIndex(prefs.dark.findData("dark"))
    hub.setup.model_more.click()
    hub.setup.precision.setCurrentIndex(hub.setup.precision.findData("fp32"))
    notice = Mock()
    monkeypatch.setattr(ui.QMessageBox, "information", notice)
    hub.setup.model_btn.click()
    assert notice.call_count == 1 and prefs.dirty() and w.config().precision == "int8"
    hub.discard_btn.click()
    assert not prefs.dirty()
    hub.setup.model_btn.click()
    wait(app, lambda: w.model_event is None)
    assert w.config().precision == hub.setup.precision.currentData() == "fp32"
    assert not prefs.dirty()
    hub.done_btn.click()


def test_settings_profile_import_blocks_navigation_until_saved(desk, app, monkeypatch, tmp_path):
    w, e, _ = desk
    pid = w.profiles.create("게임용")
    w.refresh_profiles(pid)
    w.profile_btn.click()
    hub = w.settings_dialog
    work, release = threading.Event(), threading.Event()

    def load(_):
        work.set()
        assert release.wait(timeout=4)
        return audible()

    monkeypatch.setattr(ui, "load_audio", load)
    monkeypatch.setattr(ui.QFileDialog, "getOpenFileName", lambda *a, **kw: (str(tmp_path / "sample.wav"), ""))
    hub.profiles.import_.click()
    wait(app, work.is_set)
    assert not hub.nav["general"].isEnabled()
    hub.reject()
    assert hub.isVisible()
    release.set()
    wait(app, lambda: not hub.profiles.recording)
    hub.nav["general"].click()
    assert hub.current_page == "general"
    hub.done_btn.click()
    assert len(w.profiles.get(pid).takes) == 1
    assert w.profile.currentData() == pid and not e.started


def test_settings_reset_does_not_erase_profile_or_devices(desk, app):
    w, _, _ = desk
    pid, _ = register(desk)
    w.settings.advanced = {"balanced": {"chunk_ms": 8}, "strong": {"denoise": True}}
    w.settings.theme = "dark"
    w.save()
    w.settings_btn.click()
    hub = w.settings_dialog
    hub.preferences.reset()
    hub.save_btn.click()
    saved = Settings.load(w.settings_path)
    assert saved.advanced == {} and saved.theme == "system"
    assert saved.profile == pid and w.profiles.get(pid).takes
    assert saved.input_device and saved.output_device
    hub.reject()


def test_voice_processing_scroll_and_main_model_shortcut(desk, app):
    w, _, _ = desk
    w.open_settings("processing")
    hub = w.settings_dialog
    assert list(hub.nav) == ["general", "profiles", "processing"]
    scroll = hub.pages["processing"]
    bar = scroll.verticalScrollBar()
    wait(app, lambda: bar.maximum() > 0)
    assert bar.value() == 0
    assert scroll.widget().isAncestorOf(hub.setup.model_card)
    assert scroll.widget().isAncestorOf(hub.preferences.tuning_start)
    labels = {button.text() for button in hub.findChildren(ui.QPushButton)}
    assert not {"가상 마이크", "분리 모델", "세부 조정"} & labels
    # Short window still scrolls with all ready cards collapsed.
    hub.resize(720, 420)
    app.processEvents()
    bar.setValue(bar.maximum())
    assert bar.value() > 0
    bar.setValue(0)
    hub.nav["general"].click()
    w.open_model_settings()
    wait(app, lambda: bar.value() > 0)
    assert hub.current_page == "processing"
    hub.reject()


def test_custom_is_seeded_once_and_builtins_stay_unchanged(desk, app):
    w, _, _ = desk
    wait(app, lambda: w.model_event is None)
    w.settings.advanced = {"balanced": {"precision": "fp32"}, "strong": {"chunk_ms": 16}}
    w.open_settings("processing")
    hub = w.settings_dialog
    prefs = hub.preferences
    assert not prefs.chunk.isEnabled()
    prefs.preset_select.setCurrentIndex(prefs.preset_select.findData("custom"))
    assert prefs.chunk.isEnabled()
    assert prefs.chunk.currentData() == api.PRESETS["balanced"].chunk_ms
    prefs.chunk.setCurrentIndex(prefs.chunk.findData(8))
    prefs.preset_select.setCurrentIndex(prefs.preset_select.findData("strong"))
    assert not prefs.chunk.isEnabled()
    assert prefs.chunk.currentData() == api.PRESETS["strong"].chunk_ms
    prefs.preset_select.setCurrentIndex(prefs.preset_select.findData("custom"))
    assert prefs.chunk.currentData() == 8
    hub.save_btn.click()
    saved = Settings.load(w.settings_path)
    assert w.preset.currentData() == saved.preset == "custom"
    assert saved.advanced["custom"]["precision"] == "fp32"
    assert saved.advanced["custom"]["chunk_ms"] == 8
    assert w.config("balanced").precision == "fp32"
    hub.reject()
    wait(app, lambda: w.model_event is None)
    w.preset.setCurrentIndex(w.preset.findData("strong"))
    assert w.config().chunk_ms == api.PRESETS["strong"].chunk_ms
    wait(app, lambda: w.model_event is None)
    w.preset.setCurrentIndex(w.preset.findData("custom"))
    assert w.config().chunk_ms == 8 and w.config().precision == "fp32"


def test_low_latency_denoise_saved_in_settings_drives_the_engine_config(desk, app):
    w, _, _ = desk
    wait(app, lambda: w.model_event is None)
    w.open_settings("processing")
    hub = w.settings_dialog
    prefs = hub.preferences
    prefs.preset_select.setCurrentIndex(prefs.preset_select.findData("custom"))
    prefs.chunk.setCurrentIndex(prefs.chunk.findData(8))
    prefs.buffer.setValue(0)
    prefs.denoise.setChecked(True)
    prefs.low_latency_denoise.setChecked(True)
    hub.save_btn.click()
    w.settings = Settings.load(w.settings_path)
    assert w.config().use_low_latency_denoise
    assert not w.config("balanced").use_low_latency_denoise


def test_legacy_active_tuning_becomes_custom_before_audio_starts(desk, app):
    base, _, _ = desk
    path = base.settings_path.parent / "legacy"
    Settings(preset="strong", advanced={
        "strong": {"precision": "fp32", "chunk_ms": 8, "denoise": True},
        "low": {"output_gain_db": 3},
    }).save(path / "settings.json")
    e = FakeEngine()
    w = ui.MainWindow(Path("/models"), settings_dir=path, engine=e, model_store=base.models)
    w.show()
    wait(app, lambda: w.model_event is None and w.selected_output() is not None)
    assert w.preset.currentData() == "custom" and w.config().prewarm
    assert w.config().chunk_ms == 8 and w.config().precision == "fp32" and w.config().denoise
    assert Settings.load(w.settings_path).advanced["low"]["output_gain_db"] == 3
    assert w.config("strong").chunk_ms == api.PRESETS["strong"].chunk_ms
    assert not e.started
    w.poll.stop()
    w.readiness_timer.stop()
    w.refresh_timer.stop()
    w.hooks.unregister()
    w.hide()
    w.deleteLater()
    app.processEvents()


def test_ready_sections_fold_independently_and_keep_attribution(desk, app):
    w, _, _ = desk
    wait(app, lambda: w.model_event is None)
    w.open_settings("processing")
    hub = w.settings_dialog
    cards = hub.setup
    assert cards.cable_summary.text() == "VAC 연결됨"
    assert cards.model_summary.text() == "INT8 사용 중"
    assert cards.cable_details.isHidden() and cards.model_details.isHidden()
    assert cards.cable_attribution.isVisible()
    assert ui.vac.LICENSING in cards.cable_attribution.text()
    cards.cable_more.click()
    assert cards.cable_details.isVisible() and cards.model_details.isHidden()
    cards.model_more.click()
    assert cards.cable_details.isVisible() and cards.model_details.isVisible()
    cards.cable_more.click()
    assert cards.cable_details.isHidden() and cards.model_details.isVisible()
    hub.reject()
    w.open_settings("processing")
    assert w.settings_dialog.setup.cable_details.isHidden()
    assert w.settings_dialog.setup.model_details.isHidden()
    w.settings_dialog.reject()


def test_missing_or_partial_sections_reopen_and_show_status(desk, app):
    w, _, _ = desk
    wait(app, lambda: w.model_event is None)
    w.open_settings("processing")
    hub = w.settings_dialog
    cards = hub.setup
    w.cable_state = "registered"
    w.models.ready = lambda _: False
    w.models.bytes_needed = lambda _: 122000000
    w.model_error = "다운로드에 실패했어요."
    hub.sync()
    assert cards.cable_more.isHidden() and cards.cable_details.isVisible()
    assert cards.rescan_btn.isEnabled() and cards.cable_attribution.isVisible()
    assert cards.model_more.isHidden() and cards.model_details.isVisible()
    assert cards.model_btn.isEnabled() and w.model_error in cards.model_status.text()
    hub.reject()


def test_new_cable_install_enables_short_period_without_replacing_draft_or_preset(desk, app, monkeypatch):
    w, _, _ = desk
    w.open_settings("processing")
    prefs = w.settings_dialog.preferences
    previous = w.settings.preset
    prefs.preset_select.setCurrentIndex(prefs.preset_select.findData("custom"))
    prefs.chunk.setCurrentIndex(prefs.chunk.findData(8))
    prefs.buffer.setValue(0)
    prefs.output_gain.setValue(3)
    w.cable_state, w.cable_available = "missing", True
    monkeypatch.setattr(ui.QMessageBox, "question", lambda *args: ui.QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(ui.vac, "install", lambda *args, **kw: "ready")
    w.install_cable()
    wait(app, lambda: w.cable_event is None and not w.devices_checking)
    assert w.settings.preset == previous
    assert "기존 기본 장치" in w.settings_dialog.setup.cable_result.text()
    assert prefs.dirty() and prefs.short_output_period.isChecked()
    prefs.apply()
    cfg = w.config()
    assert (cfg.chunk_ms, cfg.buffer_ms, cfg.output_gain_db, cfg.short_output_period) == (8, 0, 3, True)
    prefs.short_output_period.setChecked(False)
    prefs.apply()
    assert not w.config().short_output_period  # a later manual choice takes precedence


def test_engine_card_shows_effective_config_not_unsaved_draft(desk, app):
    w, _, _ = desk
    wait(app, lambda: w.model_event is None)
    w.preset.setCurrentIndex(w.preset.findData("strong"))
    w.open_settings("processing")
    hub = w.settings_dialog
    prefs = hub.preferences
    assert prefs.tuning_start.isAncestorOf(prefs.preset_select)
    assert prefs.tuning_start.isAncestorOf(prefs.dev)
    assert prefs.preset_select.currentText() == "강력한 분리"
    assert not any(label.text() in {"강력한 분리", "현재 프리셋"}
                   for label in prefs.tuning_start.findChildren(ui.QLabel))
    assert prefs.preset_summary.text().startswith("적용값")
    assert "모델 INT8" in prefs.preset_summary.text()
    before = prefs.preset_summary.text()
    prefs.preset_select.setCurrentIndex(prefs.preset_select.findData("custom"))
    prefs.chunk.setCurrentIndex(prefs.chunk.findData(8))
    prefs.buffer.setValue(20)
    assert prefs.preset_summary.text() == before
    hub.save_btn.click()
    assert "추론 청크 8 ms" in prefs.preset_summary.text()
    assert "추가 버퍼 20 ms" in prefs.preset_summary.text()
    hub.setup.model_more.click()
    hub.setup.precision.setCurrentIndex(hub.setup.precision.findData("fp32"))
    hub.setup.model_btn.click()
    assert "모델 FP32" in prefs.preset_summary.text()
    assert "추론 청크 8 ms" in prefs.preset_summary.text()
    wait(app, lambda: w.model_event is None)
    hub.reject()


def test_brand_icon_loads_at_shell_and_tray_sizes(desk):
    from PySide6.QtCore import QSize

    w, _, _ = desk
    icon = w.windowIcon()
    assert not icon.isNull()
    sizes = {size.width() for size in icon.availableSizes()}
    assert {16, 24, 32, 48, 256} <= sizes
    for size in (16, 32, 256):
        image = icon.pixmap(QSize(size, size)).toImage()
        assert image.width() == size
        assert image.pixelColor(0, 0).alpha() == 0
        assert any(image.pixelColor(x, size // 2).name() == "#b1e453" for x in range(size))
    assert w.tray.icon().cacheKey() == icon.cacheKey()


def test_profile_recording_prompt_countdown_cancel_and_save(desk, app, monkeypatch):
    w, e, _ = desk
    key = w.profiles.create("내 목소리")
    w.profile_btn.click()
    page = w.settings_dialog.profiles
    assert page.profile.currentData() == key
    assert not page.review_card.isVisible() and not page.use_profile.isEnabled()
    first = page.line.text()
    page.next_line.click()
    assert page.line.text() in ui.VOICE_LINES and page.line.text() != first
    calls = []
    def capture(device, seconds, event):
        calls.append((device.name, seconds, event))
        return audible()
    monkeypatch.setattr(ui, "record_input", capture)
    page.record.click()
    assert page.record_phase == "preparing" and not calls and not page.next_line.isEnabled()
    page.stop_record.click()
    assert not page.recording and not calls and not w.profiles.get(key).takes
    pending, release = threading.Event(), threading.Event()
    def in_flight(*args):
        pending.set()
        assert release.wait(2)
        return capture(*args)
    monkeypatch.setattr(ui, "record_input", in_flight)
    page.record.click()
    page.deadline = 0
    page.record_tick()
    wait(app, pending.is_set)
    page.stop_record.click()
    release.set()
    wait(app, lambda: not page.recording)
    assert not w.profiles.get(key).takes
    monkeypatch.setattr(ui, "record_input", capture)
    page.record.click()
    page.deadline = 0
    page.record_tick()
    wait(app, lambda: not page.recording)
    assert len(calls) == 2 and calls[-1][1] == ui.TARGET_SECONDS
    assert page.review_card.isVisible() and page.use_profile.isEnabled()
    assert "마이크 녹음" in page.review_state.text()
    page.use_profile.click()
    assert w.profile.currentData() == key and not e.started
    w.settings_dialog.reject()


def test_profile_browsing_and_voice_replacement_keep_main_profile(desk, app, monkeypatch, tmp_path):
    w, _, _ = desk
    active, _ = register(desk)
    second = w.profiles.create("다른 프로필")
    take = w.profiles.replace_voice(second, "내 목소리", audible())
    w.profile_btn.click()
    page = w.settings_dialog.profiles
    page.profile.setCurrentIndex(page.profile.findData(second))
    assert not page.play.isEnabled()
    assert not page.record_card.isVisible() and page.review_state.text().startswith(take.label)
    page.preview_out.setCurrentIndex(1)
    assert page.play.isEnabled()
    monkeypatch.setattr(ui.QFileDialog, "getOpenFileName", lambda *a, **kw: (str(tmp_path / "voice.wav"), ""))
    monkeypatch.setattr(ui, "load_audio", lambda _: audible() * .6)
    page.edit_voice.click()
    assert page.record_card.isVisible()
    page.import_.click()
    wait(app, lambda: not page.recording)
    assert not page.record_card.isVisible() and page.new_voice_state.isVisible()
    assert "voice" in page.new_voice_state.text() and "적용 전" in page.new_voice_state.text()
    assert w.profiles.selected_take(second) == take
    assert list(w.profiles.path(second, take.key).parent.glob("*.wav")) == [w.profiles.path(second, take.key)]
    staged = []
    monkeypatch.setattr(page.preview, "prepare", lambda data, *_: (staged.append(data) or (lambda: None)))
    page.play.click()
    assert len(staged) == 1 and np.allclose(staged[0], audible() * .6)
    page.edit_voice.click()
    assert not page.new_voice_state.isVisible() and w.profiles.selected_take(second) == take
    page.edit_voice.click()
    page.cancel_replace.click()
    assert not page.record_card.isVisible() and w.profiles.selected_take(second) == take
    page.edit_voice.click()
    page.import_.click()
    wait(app, lambda: not page.recording)
    page.apply_voice.click()
    assert not page.record_card.isVisible() and page.review_state.text().startswith("voice")
    updated = w.profiles.get(second)
    assert len(updated.takes) == 1 and updated.takes[0].key != take.key
    assert w.profiles.path(second, take.key).is_file()
    w.settings_dialog.reject()
    assert w.profile.currentData() == active



def test_cancel_voice_replacement_ignores_in_flight_capture(desk, app, monkeypatch):
    w, _, _ = desk
    key, orig = register(desk)
    w.profile_btn.click()
    page = w.settings_dialog.profiles
    entered, release = threading.Event(), threading.Event()
    def capture(*_):
        entered.set()
        assert release.wait(2)
        return audible() * .5
    monkeypatch.setattr(ui, "record_input", capture)
    page.edit_voice.click()
    page.record.click()
    page.deadline = 0
    page.record_tick()
    wait(app, entered.is_set)
    page.cancel_replace.click()
    release.set()
    wait(app, lambda: not page.recording)
    assert page.pending_voice is None and not page.record_card.isVisible()
    assert w.profiles.selected_take(key) == orig
    w.settings_dialog.reject()


def test_action_readiness_updates_when_profile_and_endpoints_change(desk, app, monkeypatch):
    w, engine, rows = desk
    assert not w.toggle.isEnabled() and not w.mic_test.isEnabled()
    assert w.file_test.isEnabled() and "음성 프로필" in w.live_hint.text()
    assert "음성 프로필" in w.tests_hint.text()
    assert not w.tray_toggle.isEnabled()
    w.toggle_run()  # Native hotkey must not bypass the visible check.
    assert not engine.started

    pid, take = register(desk)
    assert w.toggle.isEnabled() and w.tray_toggle.isEnabled() and w.mic_test.isEnabled()
    assert w.live_hint.isHidden() and w.tests_hint.isHidden()
    rows[:] = [d for d in rows if d.index != 12]  # VAC playback port without its record port.
    w.refresh_devices()
    wait(app, lambda: not w.devices_checking)
    assert w.selected_output() is not None and not w.toggle.isEnabled()
    assert "가상 마이크" in w.live_hint.text()
    assert w.mic_test.isEnabled() and w.file_test.isEnabled()

    rows.clear()
    w.refresh_devices()
    wait(app, lambda: not w.devices_checking)
    assert not w.mic_test.isEnabled() and w.file_test.isEnabled()
    assert "입력 마이크" in w.tests_hint.text()

    w.profiles.path(pid, take.key).unlink()
    assert "등록 음성 파일" in w.reference_blocker()
    monkeypatch.setattr(w, "probe_devices", Mock(side_effect=OSError("unavailable")))
    w.refresh_devices()
    wait(app, lambda: not w.devices_checking)
    assert not w.toggle.isEnabled() and not w.mic_test.isEnabled() and w.file_test.isEnabled()
    assert "새로고침" in w.tests_hint.text() and w.refresh_btn.isEnabled()


def test_file_test_needs_model_and_files_but_not_live_setup(desk, app, monkeypatch, tmp_path):
    w, _, rows = desk
    rows.clear()
    w.refresh_devices()
    wait(app, lambda: not w.devices_checking)
    assert w.file_test.isEnabled() and not w.mic_test.isEnabled() and not w.toggle.isEnabled()
    mock = Mock(return_value=(audible(), audible() / 2))
    monkeypatch.setattr(api, "file_separate", mock)

    d = ui.TestDialog(w, "file")
    assert not d.go.isEnabled() and "혼합 음성과 레퍼런스" in d.run_hint.text()
    d.start()
    assert not mock.called

    d.mixture_path = tmp_path / "mixture.wav"
    d.ref_path = tmp_path / "reference.wav"
    d.mixture_path.touch()
    d.update_controls()
    assert not d.go.isEnabled() and "레퍼런스 파일" in d.run_hint.text()
    d.ref_path.touch()
    d.update_controls()
    assert d.go.isEnabled() and d.run_hint.isHidden()
    d.go.click()
    wait(app, lambda: d.raw is not None)
    assert mock.call_args.args[:2] == (d.mixture_path, [d.ref_path])
    assert d.save.isEnabled() and not d.play_btn.isEnabled()
    assert "헤드폰" in d.play_hint.text()
    d.ref_path.unlink()
    d.update_controls()
    assert not d.go.isEnabled() and d.save.isEnabled()
    d.reject()


def test_audio_test_playback_requires_physical_output(desk):
    w, _, _ = desk
    d = ui.TestDialog(w, "file")
    d.result(("work", d.epochs), (audible(), audible(), 16000), None)
    assert d.save.isEnabled() and not d.play_btn.isEnabled()
    d.out.setCurrentIndex(1)
    assert d.play_btn.isEnabled() and d.play_hint.isHidden()
    d.out.setCurrentIndex(0)
    assert not d.play_btn.isEnabled() and "스피커" in d.play_hint.text()
    d.reject()


def test_running_session_keeps_stop_and_live_mic_available(desk, app):
    w, engine, _ = desk
    register(desk)
    w.toggle.click()
    wait(app, lambda: not w.busy_mode)
    assert w.toggle.isEnabled() and w.mic_test.isEnabled() and not w.file_test.isEnabled()
    assert "분리를 끈 뒤" in w.tests_hint.text()

    engine.state = "recovering"
    w.status_update()
    assert w.toggle.isEnabled() and not w.mic_test.isEnabled()
    assert "안정될 때" in w.tests_hint.text()
    w.toggle.click()
    wait(app, lambda: not w.busy_mode)
    assert w.mic_test.isEnabled() and w.file_test.isEnabled()


def test_live_monitor_shows_actual_provider_losses_and_playout_level(desk, monkeypatch):
    w, fake, _ = desk
    w.requested = True
    status = dict(state="running", provider="DmlExecutionProvider", input_db=-18, output_db=-90.,
                  input_discarded=384, output_discarded=768)
    monkeypatch.setattr(fake, "status", lambda: status)
    w.status_update()
    assert w.in_meter.value() > 0 and w.out_meter.value() == 0
    assert "DirectML" in w.timing.text()
    assert "입력 큐 폐기 384샘플" in w.statusline.text()
    assert "출력 폐기 768샘플" in w.statusline.text()
    assert "마이크 오버플로" not in w.statusline.text()
    status.update(provider="CPUExecutionProvider", output_db=-20., capture_overflows=1, notice="DirectML 지연")
    w.status_update()
    assert w.out_meter.value() > 0
    assert "CPU" in w.timing.text()
    assert "마이크 오버플로 1회" in w.statusline.text()
    assert w.statusline.toolTip() == "DirectML 지연"


def test_unavailable_explicit_gpu_disables_inference_until_cpu_selected(desk, app):
    w, _, _ = desk
    register(desk)
    wait(app, lambda: w.gpu_checked)
    w.preset.setCurrentIndex(w.preset.findData("custom"))
    w.settings.advanced["custom"]["device"] = "gpu"
    w.guard_controls()
    assert not any(b.isEnabled() for b in (w.toggle, w.mic_test, w.file_test))
    assert "Auto 또는 CPU" in w.live_hint.text() and "DirectML" in w.tests_hint.text()
    w.settings.advanced["custom"]["device"] = "cpu"
    w.guard_controls()
    assert all(b.isEnabled() for b in (w.toggle, w.mic_test, w.file_test))


def test_file_selectors_show_guidance_when_no_profiles_exist(desk):
    w, _, _ = desk
    d = ui.TestDialog(w, "file")
    assert d.ref_source.currentText() == "음성 파일 직접 선택"
    assert not d.ref_source.isEnabled()
    assert "등록된 음성 프로필이 없어요" in d.ref_source.toolTip()
    assert d.ref_display.placeholderText() == "남길 사람의 단독 음성 파일 선택"
    assert "최대 5분" in d.mix_display.placeholderText()
    assert "WAV 저장에는 필요 없어요" in d.out.toolTip()
    d.reject()


def test_file_test_selects_any_registered_profile_without_changing_main(desk, app, monkeypatch, tmp_path):
    w, _, _ = desk
    main, _ = register(desk)
    other = w.profiles.create("비교용")
    other_voice = w.profiles.replace_voice(other, "다른 목소리", audible())
    other_path = w.profiles.path(other, other_voice.key)
    empty = w.profiles.create("아직 미등록")
    missing = w.profiles.create("파일 없음")
    missing_voice = w.profiles.replace_voice(missing, "삭제될 음성", audible())
    w.profiles.path(missing, missing_voice.key).unlink()
    w.refresh_profiles(main)

    d = ui.TestDialog(w, "file")
    assert d.ref_source.currentData() == main
    assert d.file_reference() == w.references()[0]
    assert not d.ref_form.isRowVisible(d.ref_row)
    assert d.ref_source.findData(empty) == d.ref_source.findData(missing) == -1
    d.mixture_path = tmp_path / "mixture.wav"
    d.mixture_path.touch()
    d.ref_source.setCurrentIndex(d.ref_source.findData(other))
    assert d.file_reference() == other_path
    assert d.go.isEnabled()
    fake = Mock(return_value=(audible(), audible() / 2))
    monkeypatch.setattr(api, "file_separate", fake)
    d.go.click()
    wait(app, lambda: d.raw is not None)
    assert fake.call_args.args[1] == [other_path]
    assert w.profile.currentData() == w.settings.profile == main

    d.ref_source.setCurrentIndex(d.ref_source.findData(""))
    assert d.ref_form.isRowVisible(d.ref_row)
    assert d.raw is None and not d.save.isEnabled() and not d.go.isEnabled()
    external = tmp_path / "reference.wav"
    external.touch()
    monkeypatch.setattr(ui.QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(external), ""))
    d.ref_choose.click()
    assert d.ref_display.text() == external.name
    assert d.go.isEnabled()
    assert d.file_reference() == external
    d.ref_source.setCurrentIndex(d.ref_source.findData(other))
    other_path.unlink()
    d.update_controls()
    assert not d.go.isEnabled() and "선택한 프로필" in d.run_hint.text()
    d.ref_source.setCurrentIndex(d.ref_source.findData(""))
    assert d.file_reference() == external and d.go.isEnabled()
    d.reject()

def test_only_vac_can_be_selected_with_an_unsupported_saved_output(desk, app):
    window, _, rows = desk
    old = api.Device(15, "Output (VB-Audio Point)", 0, 16, "Windows WDM-KS", 48000)
    rows.extend([old, api.Device(16, "Line Out (Virtual Cable 1)", 0, 2, "Windows WDM-KS", 48000)])
    window.settings.output_device = ""
    window.refresh_devices()
    wait(app, lambda: not window.devices_checking)
    assert window.selected_output().index == 16
    saved = next(k for k, d in ui.endpoint_keys(rows).items() if d.index == 15)
    window.settings.output_device = saved
    window.refresh_devices()
    wait(app, lambda: not window.devices_checking)
    assert window.output.findData(saved) < 0
    assert window.selected_output() is None and window.output_blocker()


def test_optional_noise_selection_only_changes_after_successful_download(desk, app, monkeypatch):
    import hashlib
    import io
    from voxdesk.model_store import DF_FILES
    w, _, _ = desk
    blobs = {name: name.encode() for name in DF_FILES.values()}
    monkeypatch.setattr(w.noise_store, "assets", {k: (len(v), hashlib.sha256(v).hexdigest()) for k, v in blobs.items()})
    requests = []
    def fetch(url):
        name = url.rsplit("/", 1)[1]
        requests.append(name)
        return io.BytesIO(blobs[name])
    w.noise_store._fetch = fetch
    w.open_settings("processing")
    panel = w.settings_dialog.setup
    panel.noise_select.setCurrentIndex(panel.noise_select.findData("low_latency"))
    assert not requests and w.config().noise_model == "standard"
    assert not w.config().denoise and not w.inference_blocker()
    panel.noise_btn.click()
    wait(app, lambda: w.noise_event is None)
    assert requests == [DF_FILES["low_latency"]]
    assert Settings.load(w.settings_path).noise_model == w.config().noise_model == "low_latency"
    panel.noise_select.setCurrentIndex(panel.noise_select.findData("standard"))
    monkeypatch.setattr(w.noise_store, "_fetch", lambda _: io.BytesIO(b"corrupt"))
    panel.noise_btn.click()
    wait(app, lambda: w.noise_event is None)
    assert w.config().noise_model == "low_latency" and "실패" in panel.noise_status.text()
    w.settings_dialog.reject()


def test_retired_capture_option_preserves_custom_profile(tmp_path):
    path = tmp_path / "settings.json"
    original = Settings.fast_defaults()
    original.advanced["custom"].update(exclusive_input=True, buffer_ms=8)
    original.save(path)
    restored = Settings.load(path)
    assert "exclusive_input" not in restored.advanced["custom"]
    assert restored.advanced["custom"]["buffer_ms"] == 8
    assert restored.preset == "custom"
    restored.save(path)
    assert "exclusive_input" not in path.read_text(encoding="utf-8")


def test_tray_debug_log_can_toggle_while_audio_is_running(desk):
    import json
    w, engine, _ = desk
    engine.state = "running"
    w.status_update()
    path = w.root / "logs" / "audio-debug.jsonl"
    assert not path.exists()
    w.debug_action.trigger()
    w.status_update()
    row = json.loads(path.read_text(encoding="utf8").splitlines()[0])
    assert row["state"] == "running" and "config" in row
    w.debug_action.trigger()
    before = path.read_bytes()
    engine.state = "stopped"
    w.status_update()
    assert path.read_bytes() == before


def test_debug_write_failure_leaves_separation_running(desk, app):
    window, engine, _ = desk
    register(desk)
    window.toggle_run()
    wait(app, lambda: engine.state == "running" and not window.busy_mode)
    window.debug_action.trigger()
    (window.audio_debug.directory / "audio-debug.jsonl").mkdir()
    window.status_update()
    assert engine.state == "running" and window.requested
    assert not window.audio_debug.enabled and not window.debug_action.isChecked()
    assert "로그 쓰기 실패" in window.last_ui_error


def test_delayed_usb_resume_keeps_intent_until_original_mic_returns(desk, app):
    window, engine, rows = desk
    register(desk)
    window.toggle_run()
    wait(app, lambda: engine.state == "running" and not window.busy_mode)
    mic = rows.pop(0)
    window.suspended()
    wait(app, lambda: not window.busy_mode)
    assert engine.state == "stopped"
    window.resumed()
    window.refresh_devices()
    wait(app, lambda: not window.devices_checking)
    assert window.resume_requested and window.selected_input() is None
    rows.insert(0, mic)
    window.refresh_devices()
    wait(app, lambda: engine.state == "running" and not window.busy_mode)
    assert len(engine.started) == 2 and not window.resume_requested


def test_rejected_reference_preserves_previous_active_voice(desk):
    window, _, _ = desk
    key, original = register(desk)
    clipped = audible()
    clipped[::32] = 1
    with pytest.raises(ValueError):
        window.profiles.replace_voice(key, "clipped", clipped)
    assert ProfileStore(window.profiles.root).selected_take(key) == original


@pytest.mark.parametrize("output_rate", [api.MODEL_RATE, api.RATE])
@pytest.mark.parametrize("channels", [1, 2])
def test_microphone_recording_preserves_mono_and_right_only_input(monkeypatch, output_rate, channels):
    mic = api.Device(1, "USB microphone", channels, 0, "Windows WASAPI", 48000)
    t = np.arange(3 * 48000) / 48000
    right = (0.4 * np.sin(2 * np.pi * 375 * t)).astype("f")
    source = right[:, None] if channels == 1 else np.column_stack((np.zeros_like(right), right))

    class Stream:
        def __init__(self, *, channels, **kwargs):
            self.channels = channels
            self.offset = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def read(self, frames):
            start = self.offset
            self.offset += frames
            return source[start:self.offset, :self.channels], False

    audio = SimpleNamespace(query_devices=lambda i: {"name": mic.name}, InputStream=Stream)
    monkeypatch.setattr(api, "_sd", lambda: audio)
    result = ui.record_input(mic, 3, threading.Event(), output_rate=output_rate)
    expected = ui.mono16(source, 48000) if output_rate == api.MODEL_RATE else right / channels
    np.testing.assert_allclose(result, expected, atol=1e-6)


def test_endpoint_keys_survive_name_changes_and_disambiguate_twins():
    from dataclasses import replace
    mic = api.Device(1, "USB", 1, 0, "Windows WASAPI", 48000, "id-a")
    other = replace(mic, index=2, endpoint_id="id-b")
    keys = ui.endpoint_keys([mic, other])
    renamed = replace(mic, name="new name", index=42)
    assert keys["endpoint:id-a"] == mic
    assert ui.endpoint_keys([other, renamed])["endpoint:id-a"] == renamed


def test_finishing_live_record_does_not_block_qt_and_ignores_closed_result(desk, app, monkeypatch):
    w, e, _ = desk
    e.state = "running"
    dialog = ui.TestDialog(w, "mic")
    started, release = threading.Event(), threading.Event()
    def delayed(token):
        started.set()
        release.wait(2)
        return audible(), audible()
    monkeypatch.setattr(e, "end_test", delayed)
    cancelled = []
    monkeypatch.setattr(e, "begin_test", lambda seconds: 42)
    monkeypatch.setattr(e, "cancel_test", cancelled.append, raising=False)
    dialog.start()
    dialog.finish_live()
    try:
        wait(app, started.is_set)
        assert not release.is_set() and dialog.busy
        dialog.reject()
        assert cancelled == [42]
    finally:
        release.set()
    assert dialog.raw is None


def test_unwritable_debug_log_suspends_logging_and_preserves_session(desk, monkeypatch):
    w, engine, _ = desk
    engine.state = "running"
    w.debug_action.trigger()
    attempts = []

    def full(*args):
        attempts.append(1)
        raise OSError("disk full")

    monkeypatch.setattr(w.audio_debug, "sample", full)
    w.status_update()
    w.status_update()
    assert attempts == [1]
    assert engine.state == "running" and not w.debug_action.isChecked()
    assert "disk full" in w.last_ui_error


def test_native48_profile_roundtrip_and_restore(desk, app, monkeypatch):
    import soundfile as sf
    w, _, _ = desk
    old, take = register(desk)
    original = w.profiles.path(old, take.key)
    original_bytes = original.read_bytes()
    old_config = w.config()
    monkeypatch.setattr(w.native_models, "ready", lambda _: True)
    monkeypatch.setattr(w.native_models, "prepare", lambda *args, **kw: True)
    assert not hasattr(w, "voice_model")
    def switch(family):
        w.open_settings("processing")
        hub = w.settings_dialog
        cards = hub.setup
        cards.voice_model.setCurrentIndex(cards.voice_model.findData(family))
        wait(app, lambda: w.model_event is None)
        assert cards.model_btn.isEnabled()
        cards.model_btn.click()
        assert w.settings.voice_model == family
        assert hub.profiles.store is w.profiles
        assert not hub.preferences.tuning_start.isHidden() and not hub.setup.noise_card.isHidden()
        hub.close()
        wait(app, lambda: w.settings_dialog is None)
    wait(app, lambda: w.model_event is None)
    switch("native48")
    cfg = w.config().checked()
    assert cfg.native48 and cfg.threads == 1 and cfg.device == "cpu"
    assert cfg.chunk_ms == 8 and cfg.buffer_ms == 15 and cfg.short_output_period
    assert not hasattr(cfg, "super_resolution") and not cfg.denoise
    assert not w.profiles.items and w.profiles.rate == 48000
    with pytest.raises(ValueError, match="48 kHz"):
        load_audio(original, rate=48000)
    with pytest.raises(ValueError, match="48 kHz"):
        api.prepare_reference([original], True)
    pid = w.profiles.create("48 kHz")
    t = np.arange(192000) / 48000
    wave = (.1*np.sin(2*np.pi*202*t)+.03*np.sin(2*np.pi*12000*t)).astype(np.float32)
    take = w.profiles.replace_voice(pid, "고역", wave)
    w.refresh_profiles(pid)
    path = w.reference_path()
    assert sf.info(path).samplerate == 48000 and sf.info(path).subtype == "PCM_24"
    np.testing.assert_allclose(w.profiles.reference(pid), wave, atol=2e-7)
    ref = api.prepare_reference([path], True)
    assert len(ref) == 144000 and abs(np.fft.rfft(ref)[36000]) > 1000
    saved = Settings.load(w.settings_path)
    assert saved.profile == old and saved.profile48 == pid and saved.voice_model == "native48"
    w.open_settings("profiles")
    page = w.settings_dialog.profiles
    assert page.store.rate == 48000 and page.profile.currentData() == pid
    w.settings_dialog.close()
    wait(app, lambda: w.settings_dialog is None)
    switch("voxlock16")
    wait(app, lambda: w.model_event is None)
    assert w.profile.currentData() == old and w.config() == old_config
    assert original.read_bytes() == original_bytes
    switch("native48")
    assert w.reference_path() == path and w.profile.currentData() == pid


def test_native48_download_failure_retry_and_activation(desk, app, monkeypatch):
    import hashlib
    import io
    from urllib.error import HTTPError
    w, _, _ = desk
    wait(app, lambda: w.model_event is None)
    w.open_settings("processing")
    panel = w.settings_dialog.setup
    n = ui.native48
    items = {k: k.encode() for k in n.ASSETS}
    for k, value in items.items():
        monkeypatch.setitem(n.ASSETS, k, (len(value), hashlib.sha256(value).hexdigest()))
    requests = []
    deny = True
    test_secret = "hf_" + "example" + "read"
    def get(url, token):
        requests.append(url)
        assert token == test_secret
        if deny:
            raise HTTPError(url + "&redact=secret", 401, "private", {}, io.BytesIO())
        return io.BytesIO(items[url.split("/")[-1].split("?")[0]])
    monkeypatch.setattr(n, "_download", get)
    monkeypatch.setattr(ui.QInputDialog, "getText", lambda *_: (test_secret, True))
    panel.voice_model.setCurrentIndex(panel.voice_model.findData("native48"))
    wait(app, lambda: w.model_event is None)
    assert not requests and not w.is_native48
    panel.model_btn.click()
    wait(app, lambda: w.model_event is None)
    assert not w.is_native48 and "401" in panel.model_status.text()
    assert "secret" not in panel.model_status.text() and panel.model_btn.isEnabled()
    deny = False
    panel.model_btn.click()
    wait(app, lambda: w.model_event is None)
    assert len(requests) == 3 and w.is_native48 and w.model_ready()
    assert test_secret not in w.settings_path.read_text(encoding="utf-8")
    assert w.settings_dialog.profiles.store.rate == 48000
    assert panel.model_summary.text() == "48 kHz · INT8 사용 중"
    assert not list(w.native_models.root.glob("*.part"))
    w.settings_dialog.close()


def test_native48_processing_settings_are_independent(desk, app, monkeypatch):
    w, _, _ = desk
    wait(app, lambda: w.model_event is None)
    old = w.config()
    monkeypatch.setattr(w.native_models, "ready", lambda _: True)
    monkeypatch.setattr(w.native_models, "prepare", lambda *a, **k: True)
    w.open_settings("processing")
    hub = w.settings_dialog
    panel = hub.setup
    prefs = hub.preferences
    def choose(family):
        panel.voice_model.setCurrentIndex(panel.voice_model.findData(family))
        wait(app, lambda: w.model_event is None)
        panel.model_btn.click()
        assert w.settings.voice_model == family
    choose("native48")
    assert prefs.threads.isEnabled() and prefs.threads.value() == 1
    assert not hasattr(prefs, "super_resolution")
    assert not panel.noise_card.isHidden() and not prefs.audio_card.isHidden()
    assert prefs.dev.findData("gpu") == -1
    prefs.dev.setCurrentIndex(prefs.dev.findData("auto"))
    prefs.threads.setValue(3)
    prefs.buffer.setValue(18)
    prefs.input_gain.setValue(2)
    prefs.output_gain.setValue(-1)
    for widget in (prefs.denoise, prefs.prewarm, prefs.low_latency_denoise, prefs.clarity):
        widget.setChecked(True)
    hub.save_btn.click()
    cfg = w.config().checked()
    assert cfg.native48 and cfg.device == "auto" and cfg.threads == 3
    assert cfg.buffer_ms == 18 and cfg.input_gain_db == 2 and cfg.output_gain_db == -1
    assert cfg.denoise and cfg.use_low_latency_denoise and cfg.prewarm and cfg.clarity
    panel.model_more.click()
    panel.precision.setCurrentIndex(panel.precision.findData("fp16"))
    wait(app, lambda: w.model_event is None)
    assert panel.model_btn.isVisible() and panel.model_btn.isEnabled()
    panel.model_btn.click()
    assert w.config().precision == "fp16"
    choose("voxlock16")
    assert prefs.dev.findData("gpu") >= 0
    assert w.config() == old
    choose("native48")
    assert w.config() == ui.replace(cfg, precision="fp16")
    assert Settings.load(w.settings_path).advanced48["custom"]["threads"] == 3
    hub.close()


def test_native48_excludes_directml_without_changing_legacy(tmp_path):
    path = tmp_path / "settings.json"
    opts = {"custom": {"device": "gpu", "super_resolution": True}}
    Settings(voice_model="native48", preset="custom", advanced=opts, advanced48=opts).save(path)
    settings = Settings.load(path)
    assert settings.advanced48["custom"] == {"device": "cpu"}
    assert settings.advanced["custom"] == {"device": "gpu"}
    with pytest.raises(ValueError, match="CPU"):
        api.EngineConfig(native48=True, device="gpu").checked()
    assert api.EngineConfig(device="gpu").checked().device == "gpu"
